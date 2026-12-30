"""Fine-tuning (#13): frozen parameters and BatchNorm statistics, learning-rate factors, and vocabulary
extension with exact output equivalence for the existing symbols."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from lightning_fabric import Fabric

from pero_training.config import Config, load_config
from pero_training.data.lmdb import ShardedLmdbWriter, write_units
from pero_training.models import build_model, load_checkpoint
from pero_training.models.finetune import FinetuneError, extend_vocabulary, parameter_groups
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary
from pero_training.training import Trainer
from pero_training.training.trainer import TrainingError

ALPHABET = "abcdeklmnorstx"
CTC = (
    "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 2]}, {channels: 16, convs: 1, pool: [2, 2]},"
    " {channels: 16, convs: 1, pool: [2, 1]}]",
    "model.encoder.hidden=16",
    "model.encoder.layers=1",
    "model.encoder.scales=2",
    "preprocessing.line_height=24",
)
SEQ = (
    *CTC[:1],
    "preprocessing.line_height=24",
    "model.type=encoder_decoder",
    "model.encoder={type: transformer, dim: 16, heads: 2, layers: 1, ff: 32, dropout: 0}",
    "model.decoder={dim: 16, heads: 2, layers: 1, ff: 32, dropout: 0}",
    "model.auxiliary_ctc={weight: 0.3}",
)


def _tokenizer(symbols: str, kind: LayoutKind) -> CharTokenizer:
    return CharTokenizer(Vocabulary(symbols), kind)


@pytest.mark.parametrize("model_type", ["ctc", "encoder_decoder"])
def test_extended_vocabulary_keeps_the_outputs_of_existing_symbols(model_type: str) -> None:
    config = load_config(None, list(CTC if model_type == "ctc" else SEQ))
    kind = LayoutKind.CTC if model_type == "ctc" else LayoutKind.AUTOREGRESSIVE
    old, new = _tokenizer("abc ", kind), _tokenizer("abc \nx", kind)
    torch.manual_seed(0)
    model = build_model(config.model, old).eval()
    extended, resized = extend_vocabulary(model, config.model, old, new)
    extended.eval()
    images = torch.rand(2, 3, 24, 64)
    widths = torch.tensor([64, 40])
    with torch.no_grad():
        if model_type == "ctc":
            assert resized == ["output.weight", "output.bias"]
            before, after = model(images, widths).logits, extended(images, widths).logits
            assert after.shape[-1] == before.shape[-1] + 2
            assert torch.allclose(after[..., :4], before[..., :4]) and torch.allclose(
                after[..., 6], before[..., 4]
            )
        else:
            assert set(resized) == {
                "decoder.embedding.weight",
                "decoder.output.weight",
                "decoder.output.bias",
                "ctc_output.weight",
                "ctc_output.bias",
            }
            # Old prefix tokens (a, b, BOS) map to the same tokens in the new layout (BOS 4 -> 6).
            before = model(images, widths, torch.tensor([[4, 0, 1], [4, 2, 3]]))
            after = extended(images, widths, torch.tensor([[6, 0, 1], [6, 2, 3]]))
            assert torch.allclose(after.logits[..., :4], before.logits[..., :4], atol=1e-6)
            assert torch.allclose(after.logits[..., 6:], before.logits[..., 4:], atol=1e-6)
            assert after.ctc is not None and before.ctc is not None
            assert torch.allclose(after.ctc.logits[..., :4], before.ctc.logits[..., :4], atol=1e-6)
            assert torch.allclose(after.ctc.logits[..., 6], before.ctc.logits[..., 4], atol=1e-6)
    with pytest.raises(FinetuneError, match="start with all symbols"):
        extend_vocabulary(model, config.model, old, _tokenizer("bac \n", kind))


def test_parameter_groups_and_prefix_checks() -> None:
    config = load_config(None, list(CTC))
    model = build_model(config.model, _tokenizer("abc", LayoutKind.CTC))
    groups = parameter_groups(model, 0.01, {"backbone": 0.1, "backbone.layers.0": 0.5})
    scales = {(g["lr_scale"], g["weight_decay"]) for g in groups}
    assert scales == {(1.0, 0.01), (1.0, 0.0), (0.5, 0.01), (0.5, 0.0), (0.1, 0.01), (0.1, 0.0)}
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    with pytest.raises(FinetuneError, match="no parameter is named"):
        parameter_groups(model, 0.01, {"backbon": 0.1})


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("finetune")
    writer = ShardedLmdbWriter(root / "a", "png")
    write_units(
        rendered_units(16, height=24, seed=0, split="train", name="tr")
        + rendered_units(3, height=24, seed=10, split="val", name="va"),
        writer,
    )
    writer.close({})
    (root / "vocab.json").write_text(json.dumps(sorted(set(ALPHABET + " "))), encoding="utf-8")
    (root / "more.json").write_text(json.dumps([*sorted(set(ALPHABET + " ")), "Q", "Z"]), encoding="utf-8")
    return root


def _config(root: Path, *overrides: str, model: tuple[str, ...] = CTC) -> Config:
    return load_config(
        None,
        [
            *model,
            f"data.datasets=[{{name: a, path: {root / 'a'}, validation_splits: [val]}}]",
            f"training.vocabulary={root / 'vocab.json'}",
            "data.max_samples=4",
            "data.pool_size=8",
            "data.workers=0",
            "training.accelerator=cpu",
            "training.steps=3",
            "training.eval_every=3",
            "training.checkpoint_every=3",
            "training.schedule.warmup_steps=1",
            "evaluation.examples=0",
            *overrides,
        ],
    )


def _fit(config: Config, output: Path, **kwargs: Any) -> dict[str, Any]:
    return Trainer(config, output, Fabric(accelerator="cpu", devices=1), **kwargs).fit()


def test_frozen_parameters_and_statistics_stay_and_scales_apply(data_root: Path, tmp_path: Path) -> None:
    _fit(_config(data_root), tmp_path / "base")
    base = load_checkpoint(tmp_path / "base/checkpoints/latest.pt").model.state_dict()
    tuned_config = _config(data_root, "training.finetune={freeze: [backbone], lr_scale: {encoder: 0.0}}")
    _fit(tuned_config, tmp_path / "tuned", init=tmp_path / "base/checkpoints/latest.pt")
    tuned = load_checkpoint(tmp_path / "tuned/checkpoints/latest.pt").model.state_dict()
    for name, value in base.items():
        same = torch.equal(value, tuned[name])
        if name.startswith(("backbone", "encoder")):  # frozen (also BatchNorm statistics) or scale 0
            assert same, name
        elif name.startswith("output"):
            assert not same, name
    session = json.loads((tmp_path / "tuned/run.json").read_text())["sessions"][0]
    counts = session["finetune"]
    model = load_checkpoint(tmp_path / "tuned/checkpoints/latest.pt").model
    assert counts["frozen"] == sum(p.numel() for n, p in model.named_parameters() if n.startswith("backbone"))
    assert counts["trainable"] + counts["frozen"] == counts["total"]
    with pytest.raises(ValueError, match="no parameter is named"):
        _fit(_config(data_root, "training.finetune.freeze=[decoder]"), tmp_path / "bad")


def test_init_with_an_extended_vocabulary_and_resume(data_root: Path, tmp_path: Path) -> None:
    _fit(_config(data_root, model=SEQ), tmp_path / "base")
    checkpoint = tmp_path / "base/checkpoints/latest.pt"
    extended = (
        f"training.vocabulary={data_root / 'more.json'}",
        "training.finetune.extend_vocabulary=true",
        "training.steps=4",
        "training.checkpoint_every=2",
    )
    _fit(_config(data_root, *extended, model=SEQ), tmp_path / "tuned", init=checkpoint)
    loaded = load_checkpoint(tmp_path / "tuned/checkpoints/latest.pt")
    old = load_checkpoint(checkpoint).tokenizer.vocabulary.symbols
    assert loaded.tokenizer.vocabulary.symbols == (*old, "Q", "Z")
    session = json.loads((tmp_path / "tuned/run.json").read_text())["sessions"][0]
    assert session["finetune"]["added_symbols"] == ["Q", "Z"]
    assert "decoder.embedding.weight" in session["finetune"]["resized_parameters"]
    # Stopped at step 2 and resumed: equal to the uninterrupted run (the resized model is in the checkpoint).
    trainer = Trainer(
        _config(data_root, *extended, model=SEQ),
        tmp_path / "resumed",
        Fabric(accelerator="cpu", devices=1),
        init=checkpoint,
    )
    trainer.fit(until=2)
    _fit(_config(data_root, *extended, model=SEQ), tmp_path / "resumed", resume=True)
    first = torch.load(tmp_path / "tuned/checkpoints/latest.pt", weights_only=True)["model"]
    second = torch.load(tmp_path / "resumed/checkpoints/latest.pt", weights_only=True)["model"]
    assert all(torch.equal(value, second[key]) for key, value in first.items())
    # Without extend_vocabulary, windows need the separator and refuse the checkpoint.
    windows = (
        f"data.datasets=[{{name: a, path: {data_root / 'a'}, validation_splits: [val]}}]",
        "data.windows.fraction=0.5",
    )
    with pytest.raises(ValueError, match="extend_vocabulary"):
        _fit(_config(data_root, *windows, model=SEQ), tmp_path / "windows", init=checkpoint)


def test_extend_vocabulary_misuse_is_an_error(data_root: Path, tmp_path: Path) -> None:
    _fit(_config(data_root, "training.steps=1", model=SEQ), tmp_path / "base")
    checkpoint = tmp_path / "base/checkpoints/latest.pt"
    more = (f"training.vocabulary={data_root / 'more.json'}", "training.finetune.extend_vocabulary=true")
    with pytest.raises(TrainingError, match="--init"):
        _fit(_config(data_root, *more, model=SEQ), tmp_path / "scratch")
    with pytest.raises(TrainingError, match="nothing to add"):
        _fit(
            _config(
                data_root, "training.vocabulary=null", "training.finetune.extend_vocabulary=true", model=SEQ
            ),
            tmp_path / "nothing",
            init=checkpoint,
        )
    with pytest.raises(TrainingError, match="random initialization"):
        _fit(
            _config(data_root, *more, "training.finetune.freeze=[decoder]", model=SEQ),
            tmp_path / "frozen",
            init=checkpoint,
        )
