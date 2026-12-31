"""Transformer encoders and encoder–decoder models: configuration, padding independence, teacher forcing,
the loss, greedy generation, overfitting with evaluation, checkpoints, bundles and the CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pero_training.augment import model_input
from pero_training.cli import main
from pero_training.config import (
    ConfigError,
    DecoderConfig,
    EncoderConfig,
    TransformerEncoderConfig,
    load_config,
)
from pero_training.contracts import TargetBatch, VisualSequence
from pero_training.data.batching import BatchLimits, LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.evaluation import EvaluationSettings, evaluate_recognizer, gather, summarize
from pero_training.models import (
    EncoderDecoderModel,
    EncoderDecoderRecognizer,
    build_model,
    greedy_generate,
    load_checkpoint,
    save_checkpoint,
    sequence_loss,
    teacher_forcing,
)
from pero_training.models.bundle import load_model, save_bundle
from pero_training.models.checkpoint import CheckpointError
from pero_training.models.sequence import TransformerSequenceEncoder
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary

CONFIGS = Path(__file__).parent.parent / "configs"
BACKBONE = [
    "model.backbone.blocks=[{channels: 16, convs: 1, pool: [2, 2]}, {channels: 32, convs: 1, pool: [2, 2]},"
    " {channels: 48, convs: 1, pool: [2, 1]}]",
    "model.backbone.dropout=0",
]
TRANSFORMER = "{type: transformer, dim: 48, heads: 4, layers: 1, ff: 96, dropout: 0}"
SEQ = [
    *BACKBONE,
    "model.type=encoder_decoder",
    f"model.encoder={TRANSFORMER}",
    "model.decoder={dim: 48, heads: 4, layers: 1, ff: 96, dropout: 0}",
]


def tokenizer_for(texts: list[str], layout: LayoutKind = LayoutKind.AUTOREGRESSIVE) -> CharTokenizer:
    return CharTokenizer(Vocabulary.build(texts), layout)


@pytest.fixture
def rendered(tmp_path: Path) -> LineDataset:
    writer = ShardedLmdbWriter(tmp_path / "rendered", "png")
    write_units(rendered_units(8, height=24, split="test"), writer)
    writer.close({})
    return LineDataset(tmp_path / "rendered")


def test_config_sections() -> None:
    config = load_config(None, ["model.type=encoder_decoder"]).model
    assert config.decoder == DecoderConfig()  # filled in with defaults
    assert isinstance(load_config(None, ["model.encoder.hidden=16"]).model.encoder, EncoderConfig)
    encoder = load_config(None, ["model.encoder.type=transformer", "model.encoder.dim=64"]).model.encoder
    assert isinstance(encoder, TransformerEncoderConfig) and encoder.dim == 64
    with pytest.raises(ConfigError, match="allowed only there"):
        load_config(None, ["model.decoder={dim: 64}"])
    with pytest.raises(ConfigError, match="not divisible by heads"):
        load_config(None, ["model.encoder={type: transformer, dim: 30, heads: 4}"])
    with pytest.raises(ConfigError, match="hidden"):
        load_config(None, ["model.encoder={type: transformer, hidden: 30}"])  # a recurrent key


def test_small_reference_configuration() -> None:
    config = load_config(CONFIGS / "models/encoder_decoder_small.yaml")
    tokenizer = CharTokenizer(Vocabulary([chr(65 + i) for i in range(511)]), LayoutKind.AUTOREGRESSIVE)
    model = build_model(config.model, tokenizer)
    assert isinstance(model, EncoderDecoderModel) and model.stride == 8
    assert sum(p.numel() for p in model.parameters()) == 10_028_865
    tokens = torch.tensor([[511, 3, 4]])
    output = model.eval()(torch.rand(1, 3, 48, 200), torch.tensor([200]), tokens)
    assert output.logits.shape == (1, 3, 513) and output.memory_lengths.tolist() == [25]


def test_transformer_encoder_ignores_padding() -> None:
    torch.manual_seed(0)
    encoder = TransformerSequenceEncoder(TransformerEncoderConfig(dim=16, heads=2, layers=2, ff=32), 6).eval()
    alone = torch.randn(1, 13, 6)
    batch = torch.cat([torch.cat([alone, torch.randn(1, 10, 6) * 100], dim=1), torch.randn(1, 23, 6)])
    with torch.no_grad():
        single = encoder(VisualSequence(alone, torch.tensor([13]), 4.0)).features
        both = encoder(VisualSequence(batch, torch.tensor([13, 23]), 4.0)).features
        empty = encoder(VisualSequence(batch, torch.tensor([0, 23]), 4.0)).features
    assert torch.allclose(single[0], both[0, :13], atol=1e-5) and torch.all(both[0, 13:] == 0)
    assert torch.all(empty[0] == 0) and torch.allclose(empty[1], both[1], atol=1e-5)


@pytest.mark.parametrize("kind", ["ctc", "encoder_decoder"])
@pytest.mark.parametrize("width", [1, 5, 37, 40, 99])
def test_attention_models_recognize_a_line_independently_of_its_batch(kind: str, width: int) -> None:
    torch.manual_seed(0)
    if kind == "ctc":
        config = load_config(None, [*BACKBONE, f"model.encoder={TRANSFORMER}"])
        model = build_model(config.model, tokenizer_for(["abc"], LayoutKind.CTC)).eval()
    else:
        model = build_model(load_config(None, SEQ).model, tokenizer_for(["abc"])).eval()
    line = torch.rand(1, 3, 32, width)
    batch = torch.rand(3, 3, 32, 101)  # padding filled with noise, not zeros
    batch[0, :, :, :width] = line[0]
    with torch.no_grad():
        if kind == "ctc":
            alone = model(line, torch.tensor([width]))
            together = model(batch, torch.tensor([width, 101, 60]))
            frames = alone.lengths[0]
            assert torch.allclose(alone.logits[0, :frames], together.logits[0, :frames], atol=1e-5)
        else:
            tokens = torch.tensor([[3, 0, 1, 2]]).repeat(3, 1)
            alone = model(line, torch.tensor([width]), tokens[:1]).logits
            together = model(batch, torch.tensor([width, 101, 60]), tokens).logits
            assert torch.allclose(alone[0], together[0], atol=1e-5)


def test_teacher_forcing_layout() -> None:
    targets = TargetBatch(torch.tensor([[0, 1, 2], [2, 9, 9], [9, 9, 9]]), torch.tensor([3, 1, 0]), 9)
    inputs, outputs = teacher_forcing(targets, boundary=8, pad=9)
    assert inputs.tolist() == [[8, 0, 1, 2], [8, 2, 9, 9], [8, 9, 9, 9]]
    assert outputs.tolist() == [[0, 1, 2, 8], [2, 8, 9, 9], [8, 9, 9, 9]]


def test_sequence_loss_normalizes_per_line_and_excludes_empty_memory() -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 4, 6, requires_grad=True)
    outputs = torch.tensor([[0, 1, 4, 5], [2, 4, 5, 5], [4, 5, 5, 5]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = sequence_loss(logits, outputs, torch.tensor([3, 2, 0]), pad=5)
    log_probs = logits.detach().log_softmax(-1)
    first = -(log_probs[0, 0, 0] + log_probs[0, 1, 1] + log_probs[0, 2, 4]) / 3
    second = -(log_probs[1, 0, 2] + log_probs[1, 1, 4]) / 2
    assert loss.feasible.tolist() == [True, True, False] and loss.excluded == 1
    assert loss.total.dtype == torch.float32
    assert torch.allclose(loss.total, first + second) and torch.allclose(loss.loss, (first + second) / 2)
    smoothed = sequence_loss(logits, outputs, torch.tensor([3, 2, 0]), pad=5, label_smoothing=0.1)
    assert not torch.allclose(smoothed.total, loss.total)
    nothing = sequence_loss(logits, outputs, torch.tensor([0, 0, 0]), pad=5)
    assert nothing.loss.item() == 0.0 and nothing.loss.requires_grad


def test_greedy_generation_ends_lines_and_never_produces_padding() -> None:
    # Classes: text 0..2, boundary 3, padding 4 (always the largest logit, never chosen). Line 0 reads
    # "1 2" then ends, line 1 never ends, line 2 has no visual tokens.
    script = {0: [1, 2, 3, 0, 0], 1: [0, 0, 0, 0, 0]}

    def decode(memory: VisualSequence, tokens: torch.Tensor) -> torch.Tensor:
        step = tokens.shape[1] - 1
        logits = torch.zeros(tokens.shape[0], tokens.shape[1], 5)
        logits[:, -1, 4] = 100.0
        for row, choices in script.items():
            logits[row, -1, choices[step]] = 10.0
        return logits

    memory = VisualSequence(torch.zeros(3, 4, 2), torch.tensor([4, 4, 0]), 4.0)
    lines = greedy_generate(decode, memory, boundary=3, pad=4, max_length=4)
    assert [line.ids for line in lines] == [(1, 2), (0, 0, 0, 0), ()]
    assert [line.terminated for line in lines] == [True, False, True]
    probability = 1 / (1 + 3 * math.exp(-10))  # the chosen class against three others (padding excluded)
    assert lines[0].confidence == pytest.approx(probability) and lines[2].confidence == 1.0


def test_tiny_encoder_decoder_overfits_and_evaluates(rendered: LineDataset, tmp_path: Path) -> None:
    torch.manual_seed(0)
    texts = [rendered.metadata(i)["text"] for i in range(len(rendered))]
    tokenizer = tokenizer_for(texts)
    config = load_config(None, [*SEQ, "preprocessing.line_height=24"])
    model = build_model(config.model, tokenizer)
    assert isinstance(model, EncoderDecoderModel)
    batch = model_input(LineCollator(24)([rendered[i] for i in range(len(rendered))]), "cpu")
    inputs, outputs = teacher_forcing(tokenizer.targets(batch.texts), model.boundary, model.pad)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(150):
        model.train()
        output = model(batch.images, batch.context_widths(), inputs)
        loss = sequence_loss(output.logits, outputs, output.memory_lengths, model.pad)
        optimizer.zero_grad()
        loss.loss.backward()
        optimizer.step()
    assert loss.excluded == 0 and loss.loss.item() < 0.05

    limits = BatchLimits(line_height=24, max_pixels=24 * 400)  # several batches of mixed widths
    recognizer = EncoderDecoderRecognizer(model, tokenizer)
    evaluation = gather(evaluate_recognizer(rendered, recognizer, np.arange(8), limits))
    assert summarize(evaluation, EvaluationSettings())["metrics"]["diplomatic"]["overall"]["cer"] == 0.0
    assert recognizer.unterminated == 0
    short = EncoderDecoderRecognizer(model, tokenizer, max_length=3)
    assert all(len(p.text) <= 3 for p in short(batch)) and short.unterminated > 0

    path = tmp_path / "model.pt"
    save_checkpoint(path, config, tokenizer, model, {"step": 150})
    loaded = load_checkpoint(path)
    assert isinstance(loaded.model, EncoderDecoderModel) and loaded.config == config
    save_bundle(tmp_path / "bundle", config, tokenizer, model)
    with torch.no_grad():
        expected = model.eval()(batch.images, batch.context_widths(), inputs).logits
        for source in (loaded, load_model(tmp_path / "bundle")):
            actual = source.model.eval()(batch.images, batch.context_widths(), inputs).logits
            assert torch.equal(actual, expected)

    output_dir = tmp_path / "eval"
    args = [str(path), str(rendered.path), "--output", str(output_dir), "--device", "cpu", "--workers", "0"]
    assert main(["evaluate", "model", *args, "-o", "evaluation.examples=0"]) == 0
    metrics = json.loads((output_dir / "metrics.json").read_text())
    assert metrics["metrics"]["diplomatic"]["overall"]["cer"] == 0.0
    inference = metrics["inference"]
    assert inference["max_output_tokens"] == 512 and inference["unterminated_lines"] == 0


def test_layout_and_recognizer_errors(tmp_path: Path) -> None:
    config = load_config(None, SEQ)
    tokenizer = tokenizer_for(["abc"])
    model = build_model(config.model, tokenizer)
    assert isinstance(model, EncoderDecoderModel)
    ctc_tokenizer = tokenizer_for(["abc"], LayoutKind.CTC)
    with pytest.raises(ValueError, match="autoregressive layout"):
        build_model(config.model, ctc_tokenizer)
    with pytest.raises(ValueError, match="does not match"):
        EncoderDecoderRecognizer(model, ctc_tokenizer)
    with pytest.raises(CheckpointError, match="token layout"):
        save_checkpoint(
            tmp_path / "x.pt", config, CharTokenizer(Vocabulary(list("abcd")), LayoutKind.CTC), model
        )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))],
)
def test_cached_decoding_matches_full_decoding(device: str) -> None:
    from pero_training.models.attention import TransformerDecoder
    from pero_training.models.cached_decoding import CachedGreedyDecoder

    torch.manual_seed(2)  # lines that end at various steps, or at the limit
    classes, boundary, pad = 12, 10, 11
    decoder = TransformerDecoder(classes, 24, 32, 4, 2, 64, 0.0).to(device).eval()
    memory = VisualSequence(torch.randn(5, 9, 24).to(device), torch.tensor([9, 4, 0, 7, 1]), 8)

    def decode(sequence: VisualSequence, tokens: torch.Tensor) -> torch.Tensor:
        return decoder(tokens, sequence.features, sequence.lengths)

    expected = greedy_generate(decode, memory, boundary, pad, 20)
    assert [len(line.ids) for line in expected] == [7, 20, 0, 20, 4]
    for graphs in (False, True):
        cached = CachedGreedyDecoder(decoder, memory.features, memory.lengths, boundary, pad, 20, graphs, 3)
        assert (cached.graph is not None) == (graphs and device == "cuda")
        lines = cached.run()
        assert [line.ids for line in lines] == [line.ids for line in expected]
        assert [line.terminated for line in lines] == [line.terminated for line in expected]
        assert [line.confidence for line in lines] == pytest.approx([line.confidence for line in expected])
    short = greedy_generate(decode, memory, boundary, pad, 1)
    lines = CachedGreedyDecoder(decoder, memory.features, memory.lengths, boundary, pad, 1).run()
    assert [line.ids for line in lines] == [line.ids for line in short]
    with pytest.raises(ValueError, match="eval mode"):
        CachedGreedyDecoder(decoder.train(), memory.features, memory.lengths, boundary, pad, 20)
