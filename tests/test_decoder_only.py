"""Decoder-only models (#16): attention masks, batch independence, KV-cache parity, overfitting with the
shared evaluator, checkpoints, bundles, the trainer and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from lightning_fabric import Fabric

from pero_training.augment import model_input
from pero_training.cli import main
from pero_training.config import ConfigError, load_config
from pero_training.data.batching import BatchLimits, LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.evaluation import EvaluationSettings, evaluate_recognizer, gather, summarize
from pero_training.models import (
    DecoderOnlyModel,
    DecoderOnlyRecognizer,
    build_model,
    load_checkpoint,
    save_checkpoint,
    sequence_loss,
    teacher_forcing,
)
from pero_training.models.bundle import load_model, save_bundle
from pero_training.models.decoder_only import attention_mask
from pero_training.models.pero import network_problems
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary
from pero_training.training import Trainer

SEQ = [
    "model.backbone.blocks=[{channels: 16, convs: 1, pool: [2, 2]}, {channels: 32, convs: 1, pool: [2, 2]},"
    " {channels: 48, convs: 1, pool: [2, 1]}]",
    "model.backbone.dropout=0",
    "model.type=decoder_only",
    "model.encoder.type=none",
    "model.decoder={dim: 48, heads: 4, layers: 2, ff: 96, dropout: 0}",
]


def tokenizer_for(texts: list[str]) -> CharTokenizer:
    return CharTokenizer(Vocabulary.build(texts), LayoutKind.AUTOREGRESSIVE)


@pytest.fixture
def rendered(tmp_path: Path) -> LineDataset:
    writer = ShardedLmdbWriter(tmp_path / "rendered", "png")
    write_units(rendered_units(8, height=24, split="test"), writer)
    writer.close({})
    return LineDataset(tmp_path / "rendered")


def test_config_and_attention_mask() -> None:
    config = load_config(None, ["model.type=decoder_only"])
    assert config.model.decoder is not None and config.model.prefix_attention == "bidirectional"
    with pytest.raises(ConfigError, match="decoder"):
        load_config(None, ["model.decoder={dim: 8}"])
    with pytest.raises(ConfigError, match="prefix_attention"):
        load_config(None, ["model.prefix_attention=causal"])
    assert network_problems(config) and "no PERO OCR engine" in network_problems(config)[-1]
    # Prefix of 2 context tokens padded to 3, then 2 text tokens.
    mask = attention_mask(torch.tensor([2]), 3, 2, bidirectional=True)[0, 0].int().tolist()
    assert mask == [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 1, 0, 1, 0], [1, 1, 0, 1, 1]]
    causal = attention_mask(torch.tensor([2]), 3, 2, bidirectional=False)[0, 0].int().tolist()
    assert causal[:2] == [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0]] and causal[3:] == mask[3:]


def test_small_reference_configuration() -> None:
    config = load_config(Path(__file__).parent.parent / "configs/models/decoder_only_small.yaml")
    tokenizer = CharTokenizer(Vocabulary([chr(65 + i) for i in range(511)]), LayoutKind.AUTOREGRESSIVE)
    model = build_model(config.model, tokenizer)
    assert isinstance(model, DecoderOnlyModel) and model.stride == 8
    assert sum(p.numel() for p in model.parameters()) == 8_974_145
    output = model.eval()(torch.rand(1, 3, 48, 200), torch.tensor([200]), torch.tensor([[511, 3, 4]]))
    assert output.logits.shape == (1, 3, 513) and output.memory_lengths.tolist() == [25]


@pytest.mark.parametrize("prefix", ["bidirectional", "causal"])
@pytest.mark.parametrize("width", [1, 5, 37, 99])
def test_a_line_is_recognized_independently_of_its_batch(prefix: str, width: int) -> None:
    torch.manual_seed(0)
    config = load_config(None, [*SEQ, f"model.prefix_attention={prefix}"])
    model = build_model(config.model, tokenizer_for(["abc"])).eval()
    line = torch.rand(1, 3, 32, width)
    batch = torch.rand(3, 3, 32, 101)  # padding filled with noise, not zeros
    batch[0, :, :, :width] = line[0]
    tokens = torch.tensor([[3, 0, 1, 2]]).repeat(3, 1)
    with torch.no_grad():
        alone = model(line, torch.tensor([width]), tokens[:1]).logits
        together = model(batch, torch.tensor([width, 101, 60]), tokens).logits
    assert torch.allclose(alone[0], together[0], atol=1e-5)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))],
)
def test_cached_decoding_with_graphs_matches_full_decoding(device: str) -> None:
    from pero_training.contracts import VisualSequence
    from pero_training.models.cached_decoding import CachedDecoderOnly
    from pero_training.models.encoder_decoder import greedy_generate

    torch.manual_seed(12)  # lines that end at various steps, or at the limit
    config = load_config(None, [*SEQ, "preprocessing.line_height=24"])
    model = build_model(config.model, tokenizer_for(["abcdefghi"]))
    assert isinstance(model, DecoderOnlyModel)
    model = model.to(device).eval()
    with torch.no_grad():
        model.output.bias[model.boundary] -= 0.5
        memory = VisualSequence(torch.randn(5, 9, 48).to(device), torch.tensor([9, 4, 0, 7, 1]), 8)
        expected = greedy_generate(model.decode, memory, model.boundary, model.pad, 20)
        assert [len(line.ids) for line in expected] == [20, 2, 0, 7, 12]
        for graphs in (False, True):
            cached = CachedDecoderOnly(model, memory, 20, graphs, check_every=3)
            assert (cached.graph is not None) == (graphs and device == "cuda")
            lines = cached.run()
            assert [line.ids for line in lines] == [line.ids for line in expected]
            assert [line.terminated for line in lines] == [line.terminated for line in expected]
            assert [line.confidence for line in lines] == pytest.approx(
                [line.confidence for line in expected], rel=1e-4
            )
        short = greedy_generate(model.decode, memory, model.boundary, model.pad, 1)
        lines = CachedDecoderOnly(model, memory, 1).run()  # warm-up steps stay within one step's buffers
        assert [line.ids for line in lines] == [line.ids for line in short]
    with pytest.raises(ValueError, match="eval mode"):
        CachedDecoderOnly(model.train(), memory, 20)


def test_tiny_decoder_only_overfits_and_the_cache_gives_the_same_results(
    rendered: LineDataset, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    texts = [rendered.metadata(i)["text"] for i in range(len(rendered))]
    tokenizer = tokenizer_for(texts)
    config = load_config(None, [*SEQ, "preprocessing.line_height=24"])
    model = build_model(config.model, tokenizer)
    assert isinstance(model, DecoderOnlyModel)
    batch = model_input(LineCollator(24)([rendered[i] for i in range(len(rendered))]), "cpu")
    inputs, outputs = teacher_forcing(tokenizer.targets(batch.texts), model.boundary, model.pad)
    optimizer = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(200):
        model.train()
        output = model(batch.images, batch.context_widths(), inputs)
        loss = sequence_loss(output.logits, outputs, output.memory_lengths, model.pad)
        optimizer.zero_grad()
        loss.loss.backward()
        optimizer.step()
    assert loss.loss.item() < 0.05

    limits = BatchLimits(line_height=24, max_pixels=24 * 400)  # several batches of mixed widths
    cached, rerun = (
        DecoderOnlyRecognizer(model, tokenizer),
        DecoderOnlyRecognizer(model, tokenizer, cache=False),
    )
    evaluation = gather(evaluate_recognizer(rendered, cached, np.arange(8), limits))
    assert summarize(evaluation, EvaluationSettings())["metrics"]["diplomatic"]["overall"]["cer"] == 0.0
    assert cached.unterminated == 0
    # Cache parity, also for unfinished lines of a short limit.
    for limit in (None, 3):
        a = DecoderOnlyRecognizer(model, tokenizer, max_length=limit)(batch)
        b = DecoderOnlyRecognizer(model, tokenizer, max_length=limit, cache=False)(batch)
        assert [p.text for p in a] == [p.text for p in b]
        assert [p.confidence for p in a] == pytest.approx([p.confidence for p in b], rel=1e-4)
    assert [p.text for p in rerun(batch)] == texts

    path = tmp_path / "model.pt"
    save_checkpoint(path, config, tokenizer, model)
    save_bundle(tmp_path / "bundle", config, tokenizer, model)
    with torch.no_grad():
        expected = model.eval()(batch.images, batch.context_widths(), inputs).logits
        for source in (load_checkpoint(path), load_model(tmp_path / "bundle")):
            assert isinstance(source.model, DecoderOnlyModel)
            assert torch.equal(
                source.model.eval()(batch.images, batch.context_widths(), inputs).logits, expected
            )
    output_dir = tmp_path / "eval"
    args = [str(path), str(rendered.path), "--output", str(output_dir), "--device", "cpu", "--workers", "0"]
    assert main(["evaluate", "model", *args, "-o", "evaluation.examples=0"]) == 0
    metrics = json.loads((output_dir / "metrics.json").read_text())
    assert metrics["metrics"]["diplomatic"]["overall"]["cer"] == 0.0
    assert metrics["inference"]["unterminated_lines"] == 0


def test_trainer_runs_a_decoder_only_model(tmp_path: Path) -> None:
    writer = ShardedLmdbWriter(tmp_path / "a", "png")
    write_units(
        rendered_units(12, height=24, seed=0, split="train", name="tr")
        + rendered_units(3, height=24, seed=10, split="val", name="va"),
        writer,
    )
    writer.close({})
    vocabulary = tmp_path / "vocab.json"
    vocabulary.write_text(json.dumps(sorted(set("abcdeklmnorstx "))), encoding="utf-8")
    config = load_config(
        None,
        [
            *SEQ,
            "preprocessing.line_height=24",
            f"data.datasets=[{{name: a, path: {tmp_path / 'a'}, validation_splits: [val]}}]",
            f"training.vocabulary={vocabulary}",
            "data.max_samples=4",
            "data.pool_size=8",
            "data.workers=0",
            "training.accelerator=cpu",
            "training.steps=3",
            "training.eval_every=3",
            "training.checkpoint_every=3",
            "evaluation.examples=0",
        ],
    )
    summary = Trainer(config, tmp_path / "run", Fabric(accelerator="cpu", devices=1)).fit()
    assert summary["state"]["step"] == 3 and "cer" in summary["validation"]
    assert isinstance(load_checkpoint(tmp_path / "run/checkpoints/latest.pt").model, DecoderOnlyModel)


def test_lora_adapts_the_decoder_only_stack() -> None:
    from pero_training.models.lora import apply_lora

    torch.manual_seed(0)
    model = build_model(load_config(None, SEQ).model, tokenizer_for(["abc"])).eval()
    images, widths, tokens = torch.rand(2, 3, 32, 40), torch.tensor([40, 21]), torch.tensor([[3, 0], [3, 1]])
    with torch.no_grad():
        before = model(images, widths, tokens).logits
        adapted = apply_lora(model, ["layers.*"], 2, 4.0, 0.0)
        assert len(adapted) == 2 * 5 and torch.equal(model(images, widths, tokens).logits, before)
