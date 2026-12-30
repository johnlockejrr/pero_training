"""LoRA adapters (#47): equivalence of merged weights, training only the adapters, exact resume, adapter
files bound to their base model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from lightning_fabric import Fabric

from pero_training.cli import main
from pero_training.config import Config, load_config
from pero_training.data.lmdb import ShardedLmdbWriter, write_units
from pero_training.models import build_model, load_checkpoint
from pero_training.models.lora import LoraError, LoRALinear, apply_lora, lora_modules, merged_state_dict
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary
from pero_training.training import Trainer
from pero_training.training.trainer import TrainingError

ALPHABET = "abcdeklmnorstx"
SEQ = (
    "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 2]}, {channels: 16, convs: 1, pool: [2, 2]},"
    " {channels: 16, convs: 1, pool: [2, 1]}]",
    "preprocessing.line_height=24",
    "model.type=encoder_decoder",
    "model.encoder={type: transformer, dim: 16, heads: 2, layers: 1, ff: 32, dropout: 0}",
    "model.decoder={dim: 16, heads: 2, layers: 1, ff: 32, dropout: 0}",
)


def _outputs(model: torch.nn.Module) -> torch.Tensor:
    torch.manual_seed(1)
    images, widths = torch.rand(2, 3, 24, 64), torch.tensor([64, 40])
    with torch.no_grad():
        return model.eval()(images, widths, torch.tensor([[4, 0, 1], [4, 2, 3]])).logits


def test_merged_weights_give_the_outputs_of_the_adapted_model() -> None:
    config = load_config(None, list(SEQ))
    tokenizer = CharTokenizer(Vocabulary("abc "), LayoutKind.AUTOREGRESSIVE)
    torch.manual_seed(0)
    model = build_model(config.model, tokenizer)
    before = _outputs(model)
    adapted = apply_lora(model, ["encoder.core.layers.*", "decoder.layers.*.feed_forward.*"], 4, 8.0, 0.0)
    assert (
        "encoder.core.layers.0.attention.query" in adapted
        and "decoder.layers.0.feed_forward.layers.0" in adapted
    )
    assert "decoder.layers.0.self_attention.query" not in adapted
    assert torch.allclose(_outputs(model), before)  # B = 0: the original model
    for module in lora_modules(model).values():
        torch.nn.init.normal_(module.lora_b, std=0.1)
    changed = _outputs(model)
    assert not torch.allclose(changed, before)
    plain = build_model(config.model, tokenizer)
    plain.load_state_dict(merged_state_dict(model))
    assert not any(isinstance(m, LoRALinear) for m in plain.modules())
    assert torch.allclose(_outputs(plain), changed, atol=1e-5)
    with pytest.raises(LoraError, match="match no linear layer"):
        apply_lora(build_model(config.model, tokenizer), ["encoder.nothing.*"], 4, 8.0, 0.0)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("lora")
    writer = ShardedLmdbWriter(root / "a", "png")
    write_units(
        rendered_units(16, height=24, seed=0, split="train", name="tr")
        + rendered_units(3, height=24, seed=10, split="val", name="va"),
        writer,
    )
    writer.close({})
    (root / "vocab.json").write_text(json.dumps(sorted(set(ALPHABET + " "))), encoding="utf-8")
    (root / "more.json").write_text(json.dumps(sorted(set(ALPHABET + " QZ"))), encoding="utf-8")
    return root


def _config(root: Path, *overrides: str) -> Config:
    return load_config(
        None,
        [
            *SEQ,
            f"data.datasets=[{{name: a, path: {root / 'a'}, validation_splits: [val]}}]",
            f"training.vocabulary={root / 'vocab.json'}",
            "data.max_samples=4",
            "data.pool_size=8",
            "data.workers=0",
            "training.accelerator=cpu",
            "training.steps=4",
            "training.eval_every=4",
            "training.checkpoint_every=2",
            "training.schedule.warmup_steps=1",
            "training.optimizer.lr=0.01",
            "evaluation.examples=0",
            *overrides,
        ],
    )


def _fit(config: Config, output: Path, **kwargs: Any) -> dict[str, Any]:
    return Trainer(config, output, Fabric(accelerator="cpu", devices=1), **kwargs).fit()


LORA = "training.finetune.lora={rank: 2, alpha: 4, targets: [encoder.core.layers.*, decoder.layers.*]}"


def test_lora_fine_tuning_resumes_and_its_adapter_reproduces_it(data_root: Path, tmp_path: Path) -> None:
    _fit(_config(data_root, "training.steps=2"), tmp_path / "base")
    base_path = tmp_path / "base/checkpoints/latest.pt"
    base = load_checkpoint(base_path)
    _fit(_config(data_root, LORA), tmp_path / "tuned", init=base_path)
    tuned = load_checkpoint(tmp_path / "tuned/checkpoints/latest.pt")  # an ordinary model: merged weights
    assert not any(isinstance(m, LoRALinear) for m in tuned.model.modules())
    adapted = tuned.training["lora"]["adapted"]  # type: ignore[index]
    base_state, tuned_state = base.model.state_dict(), tuned.model.state_dict()
    for name, value in base_state.items():
        module = name.rsplit(".", 1)[0]
        same = torch.equal(value, tuned_state[name])
        assert same != (module in adapted and name.endswith(".weight")), name  # only adapted weights change
    session = json.loads((tmp_path / "tuned/run.json").read_text())["sessions"][0]
    assert session["finetune"]["trainable"] == sum(
        v.numel()
        for k, v in tuned.training["lora"]["state"].items()
        if "lora_" in k  # type: ignore[index]
    )
    # Interrupted after step 2 and resumed: equal to the uninterrupted run.
    Trainer(
        _config(data_root, LORA), tmp_path / "resumed", Fabric(accelerator="cpu", devices=1), init=base_path
    ).fit(until=2)
    _fit(_config(data_root, LORA), tmp_path / "resumed", resume=True)
    resumed = torch.load(tmp_path / "resumed/checkpoints/latest.pt", weights_only=True)
    assert all(torch.equal(v, resumed["model"][k]) for k, v in tuned_state.items())
    # The adapter file applied to the base gives the fine-tuned model.
    adapter, merged = tmp_path / "adapter.pt", tmp_path / "merged.pt"
    assert (
        main(["model", "adapter", str(tmp_path / "tuned/checkpoints/latest.pt"), "--output", str(adapter)])
        == 0
    )
    assert main(["model", "apply-adapter", str(base_path), str(adapter), "--output", str(merged)]) == 0
    assert torch.allclose(_outputs(load_checkpoint(merged).model), _outputs(tuned.model), atol=1e-5)
    # ... but not to another base.
    other = tmp_path / "other.pt"
    _fit(_config(data_root, "training.steps=1"), tmp_path / "other")
    assert (
        main(
            [
                "model",
                "apply-adapter",
                str(tmp_path / "other/checkpoints/latest.pt"),
                str(adapter),
                "--output",
                str(other),
            ]
        )
        == 2
    )


def test_adapter_file_needs_a_pure_lora_run(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fit(_config(data_root, "training.steps=1"), tmp_path / "base")
    trainable = LORA[:-1] + ", trainable: [decoder.output]}"
    _fit(
        _config(data_root, trainable, "training.steps=1"),
        tmp_path / "tuned",
        init=tmp_path / "base/checkpoints/latest.pt",
    )
    code = main(
        [
            "model",
            "adapter",
            str(tmp_path / "tuned/checkpoints/latest.pt"),
            "--output",
            str(tmp_path / "a.pt"),
        ]
    )
    assert code == 2 and "other than the adapters" in capsys.readouterr().err
    assert (
        main(
            [
                "model",
                "adapter",
                str(tmp_path / "base/checkpoints/latest.pt"),
                "--output",
                str(tmp_path / "b.pt"),
            ]
        )
        == 2
    )


def test_lora_trains_the_rows_of_added_symbols_and_refuses_misuse(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fit(_config(data_root, "training.steps=2"), tmp_path / "base")
    base_path = tmp_path / "base/checkpoints/latest.pt"
    extended = (
        LORA,
        f"training.vocabulary={data_root / 'more.json'}",
        "training.finetune.extend_vocabulary=true",
    )
    _fit(_config(data_root, *extended), tmp_path / "tuned", init=base_path)
    tuned = load_checkpoint(tmp_path / "tuned/checkpoints/latest.pt")
    lora = tuned.training["lora"]  # type: ignore[index]
    assert "decoder.embedding.weight" in lora["resized_parameters"] and not lora["adapter_only"]
    # The rows of Q and Z trained: they differ from a fresh extension with the same seed.
    torch.manual_seed(0)
    from pero_training.models.finetune import extend_vocabulary

    base = load_checkpoint(base_path)
    fresh, _ = extend_vocabulary(base.model, base.config.model, base.tokenizer, tuned.tokenizer)
    q = tuned.tokenizer.vocabulary.symbols.index("Q")
    assert not torch.equal(
        tuned.model.state_dict()["decoder.embedding.weight"][q],
        fresh.state_dict()["decoder.embedding.weight"][q],
    )
    capsys.readouterr()
    assert (
        main(
            [
                "model",
                "adapter",
                str(tmp_path / "tuned/checkpoints/latest.pt"),
                "--output",
                str(tmp_path / "a.pt"),
            ]
        )
        == 2
    )
    assert "other than the adapters" in capsys.readouterr().err
    # Resumed: equal to the uninterrupted run, the resized parameters still train.
    Trainer(
        _config(data_root, *extended),
        tmp_path / "resumed",
        Fabric(accelerator="cpu", devices=1),
        init=base_path,
    ).fit(until=2)
    _fit(_config(data_root, *extended), tmp_path / "resumed", resume=True)
    resumed = torch.load(tmp_path / "resumed/checkpoints/latest.pt", weights_only=True)["model"]
    assert all(torch.equal(v, resumed[k]) for k, v in tuned.model.state_dict().items())
    with pytest.raises(TrainingError, match="--init"):
        _fit(_config(data_root, LORA), tmp_path / "scratch")
    with pytest.raises(TrainingError, match=r"lora\.targets adapt"):
        _fit(
            _config(data_root, LORA, "training.finetune.freeze=[decoder]"),
            tmp_path / "overlap",
            init=base_path,
        )
