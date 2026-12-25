from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pero_training.augment import model_input
from pero_training.cli import main
from pero_training.config import Config, EncoderConfig, ModelConfig, load_config
from pero_training.contracts import SamplePlacement, TargetBatch, VisualSequence
from pero_training.data.batching import BatchLimits, LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.evaluation import EvaluationSettings, evaluate_recognizer, gather, summarize
from pero_training.models import (
    CtcOutput,
    CtcRecognizer,
    build_ctc_model,
    ctc_loss,
    greedy_decode,
    load_checkpoint,
    save_checkpoint,
    token_spans,
)
from pero_training.models.checkpoint import CheckpointError
from pero_training.models.ctc import required_frames
from pero_training.models.legacy import _legacy_layer_names, import_legacy_state_dict
from pero_training.models.sequence import MultiscaleRecurrent
from pero_training.testing.datasets import rendered_units
from pero_training.text.normalization import NormalizationPolicy
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary

TINY = [
    "model.backbone.blocks=[{channels: 16, convs: 1, pool: [2, 2]}, {channels: 32, convs: 1, pool: [2, 2]},"
    " {channels: 48, convs: 1, pool: [2, 1]}]",
    "model.backbone.dropout=0",
    "model.encoder.hidden=48",
    "model.encoder.layers=1",
    "model.encoder.scales=2",
]


def tiny_config(*overrides: str) -> Config:
    return load_config(None, [*TINY, *overrides])


def tokenizer_for(texts: list[str]) -> CharTokenizer:
    return CharTokenizer(Vocabulary.build(texts), LayoutKind.CTC)


@pytest.fixture
def rendered(tmp_path: Path) -> LineDataset:
    writer = ShardedLmdbWriter(tmp_path / "rendered", "png")
    write_units(rendered_units(8, height=24, split="test"), writer)
    writer.close({})
    return LineDataset(tmp_path / "rendered")


def test_reference_architecture_size_and_stride() -> None:
    model = build_ctc_model(ModelConfig(), tokenizer_for(["ab"]))
    assert model.stride == 4
    output = model.eval()(torch.rand(2, 3, 48, 100), torch.tensor([100, 37]))
    assert output.logits.shape == (2, 25, 3)
    assert output.lengths.tolist() == [25, 9]  # tokens whose centre 4t + 2 lies inside the context
    assert output.offset == 2.0 and output.frame_to_input_x(3) == 14.0
    reference = build_ctc_model(
        ModelConfig(), CharTokenizer(Vocabulary([chr(65 + i) for i in range(511)]), "ctc")
    )
    parameters = sum(p.numel() for p in reference.parameters())
    assert parameters == 17_102_144  # PERO's VGG_LSTM_B64_L17_S4_CB4 with 511 characters


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 37, 38, 39, 40, 41, 42, 43, 99])
def test_a_line_is_recognized_independently_of_its_batch(width: int) -> None:
    torch.manual_seed(0)
    model = build_ctc_model(tiny_config().model, tokenizer_for(["abc"])).eval()
    line = torch.rand(1, 3, 32, width)
    batch = torch.rand(3, 3, 32, 101)  # padding filled with noise, not zeros
    batch[0, :, :, :width] = line[0]
    expected = -(-(width - 2) // 4) if width > 2 else 0  # frames centred at 4t + 2 inside the line
    with torch.no_grad():
        alone = model(line, torch.tensor([width]))
        together = model(batch, torch.tensor([width, 101, 60]))
    assert alone.lengths.tolist() == [expected] and together.lengths[0].item() == expected
    assert torch.allclose(alone.logits[0, :expected], together.logits[0, :expected], atol=1e-5)
    decoded = greedy_decode(alone)[0]
    assert all(end <= expected for _, end in decoded.frames)


def test_a_sample_without_context_has_no_frames() -> None:
    model = build_ctc_model(tiny_config().model, tokenizer_for(["abc"])).eval()
    with torch.no_grad():
        output = model(torch.rand(2, 3, 32, 20), torch.tensor([0, 20]))
    assert output.lengths.tolist() == [0, 5] and greedy_decode(output)[0].ids == ()
    loss = ctc_loss(output, TargetBatch(torch.tensor([[0], [1]]), torch.tensor([1, 1]), 3))
    assert loss.feasible.tolist() == [False, True] and torch.isfinite(loss.loss)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_recurrent_encoder_ignores_padding(cell: str) -> None:
    torch.manual_seed(0)
    encoder = MultiscaleRecurrent(EncoderConfig(cell=cell, hidden=8, layers=1, scales=3), 6).eval()
    alone = torch.randn(1, 13, 6)
    padded = torch.cat([alone, torch.randn(1, 10, 6) * 100], dim=1)
    other = torch.randn(1, 23, 6)
    batch = torch.cat([padded, other])
    with torch.no_grad():
        single = encoder(VisualSequence(alone, torch.tensor([13]), 4.0)).features
        both = encoder(VisualSequence(batch, torch.tensor([13, 23]), 4.0)).features
        empty = encoder(VisualSequence(batch, torch.tensor([0, 23]), 4.0)).features
    assert torch.allclose(single[0], both[0, :13], atol=1e-5)
    assert torch.all(both[0, 13:] == 0)
    assert torch.all(empty[0] == 0) and torch.allclose(empty[1], both[1], atol=1e-5)


def test_required_frames_count_repeats() -> None:
    ids = torch.tensor([[1, 1, 2, 2], [1, 2, 1, 0], [3, 3, 0, 0]])
    lengths = torch.tensor([4, 3, 1])
    assert required_frames(ids, lengths).tolist() == [6, 3, 1]  # the padding repeat in row 3 is ignored


def _output(logits: list[list[list[float]]], lengths: list[int]) -> CtcOutput:
    return CtcOutput(torch.tensor(logits), torch.tensor(lengths), 4.0, 2.0)


def test_ctc_loss_excludes_infeasible_samples_and_runs_in_fp32() -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 4, 3, requires_grad=True)
    output = CtcOutput(logits.to(torch.bfloat16), torch.tensor([4, 4, 2]), 4.0, 2.0)
    targets = TargetBatch(torch.tensor([[0, 0, 1], [0, 1, 0], [1, 1, 2]]), torch.tensor([2, 0, 2]), 2)
    result = ctc_loss(output, targets)
    assert result.feasible.tolist() == [True, True, False] and result.excluded == 1  # "11" needs 3 frames
    assert result.loss.dtype == torch.float32 and torch.isfinite(result.loss)
    result.loss.backward()
    assert logits.grad is not None and torch.all(logits.grad[2] == 0) and logits.grad[1].abs().sum() > 0


def test_ctc_loss_of_an_all_infeasible_batch_is_zero_with_gradient() -> None:
    logits = torch.randn(1, 2, 3, requires_grad=True)
    result = ctc_loss(
        CtcOutput(logits, torch.tensor([2]), 4.0, 2.0),
        TargetBatch(torch.tensor([[0, 0]]), torch.tensor([2]), 2),
    )
    assert result.excluded == 1 and result.loss.item() == 0
    result.loss.backward()


def test_greedy_decoding_merges_repeats_and_drops_blanks() -> None:
    a, b, blank = [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]
    output = _output([[a, a, blank, a, b, b, blank, blank], [blank, b, a, a, a, a, a, a]], [8, 3])
    first, second = greedy_decode(output)
    assert first.ids == (0, 0, 1) and first.frames == ((0, 2), (3, 4), (4, 6))
    assert second.ids == (1, 0) and second.frames == ((1, 2), (2, 3))  # frames beyond the length ignored
    assert 0.9 < first.confidence <= 1.0
    placement = SamplePlacement.whole_line("l", 50, 3, scale=0.5)  # crop x = 2 * input x
    spans = token_spans(first, output, placement)
    assert [(s.x_start, s.x_end) for s in spans] == [(0.0, 16.0), (24.0, 32.0), (32.0, 48.0)]
    empty = greedy_decode(_output([[blank, blank]], [0]))[0]
    assert empty.ids == () and empty.confidence == 1.0


def test_tiny_model_overfits_and_evaluates(rendered: LineDataset, tmp_path: Path) -> None:
    torch.manual_seed(0)
    texts = [rendered.metadata(i)["text"] for i in range(len(rendered))]
    tokenizer = tokenizer_for(texts)
    config = tiny_config("preprocessing.line_height=24")
    model = build_ctc_model(config.model, tokenizer)
    batch = model_input(LineCollator(24)([rendered[i] for i in range(len(rendered))]), "cpu")
    targets = tokenizer.targets(batch.texts)
    optimizer = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(250):
        model.train()
        loss = ctc_loss(model(batch.images, batch.context_widths()), targets)
        optimizer.zero_grad()
        loss.loss.backward()
        optimizer.step()
    assert loss.excluded == 0 and loss.loss.item() < 0.1

    limits = BatchLimits(line_height=24, max_pixels=24 * 400)  # several batches of mixed widths
    settings = EvaluationSettings()
    evaluation = gather(evaluate_recognizer(rendered, CtcRecognizer(model, tokenizer), np.arange(8), limits))
    assert summarize(evaluation, settings)["metrics"]["diplomatic"]["overall"]["cer"] == 0.0

    path = tmp_path / "model.pt"
    save_checkpoint(path, config, tokenizer, model, {"step": 250})
    loaded = load_checkpoint(path)
    assert loaded.training == {"step": 250} and loaded.config == config
    with torch.no_grad():
        expected = model.eval()(batch.images, batch.context_widths()).logits
        assert torch.equal(loaded.model.eval()(batch.images, batch.context_widths()).logits, expected)

    output = tmp_path / "eval"
    args = [str(path), str(rendered.path), "--output", str(output), "--device", "cpu", "--workers", "0"]
    assert main(["evaluate", "model", *args, "-o", "evaluation.examples=2"]) == 0
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["metrics"]["diplomatic"]["overall"]["cer"] == 0.0
    too_small = ["--output", str(tmp_path / "none"), "--max-pixels", "100"]
    assert main(["evaluate", "model", *args[:2], *too_small, "--device", "cpu", "--workers", "0"]) == 2
    assert not (tmp_path / "none").exists()
    assert metrics["timing"]["conditions"]["precision"] == "fp32"


def test_recognizer_and_checkpoint_errors(tmp_path: Path) -> None:
    tokenizer = tokenizer_for(["abc"])
    model = build_ctc_model(tiny_config().model, tokenizer)
    with pytest.raises(ValueError, match="does not match"):
        CtcRecognizer(model, tokenizer_for(["ab"]))
    with pytest.raises(ValueError, match="CTC layout"):
        build_ctc_model(tiny_config().model, CharTokenizer(Vocabulary(["a"]), LayoutKind.AUTOREGRESSIVE))
    path = tmp_path / "x.pt"
    torch.save({"format": "other"}, path)
    with pytest.raises(CheckpointError, match="not a pero_training checkpoint"):
        load_checkpoint(path)
    torch.save({"format": "pero_training.checkpoint", "format_version": 99}, path)
    with pytest.raises(CheckpointError, match="version 99"):
        load_checkpoint(path)
    with pytest.raises(CheckpointError, match="cannot read"):
        load_checkpoint(tmp_path / "missing.pt")
    config = tiny_config()
    with pytest.raises(CheckpointError, match="contradicts the text config"):
        identity = CharTokenizer(Vocabulary(list("abc")), LayoutKind.CTC, NormalizationPolicy.IDENTITY)
        save_checkpoint(path, config, identity, build_ctc_model(config.model, identity))
    with pytest.raises(CheckpointError, match="classes"):
        save_checkpoint(path, config, tokenizer_for(["ab"]), model)
    with pytest.raises(CheckpointError, match="different model config"):
        save_checkpoint(path, load_config(), tokenizer, model)


def _legacy_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """``model``'s state dict under PERO's parameter names (the inverse of the import mapping)."""
    inverse = {ours: legacy for legacy, ours in _legacy_layer_names(ModelConfig()).items()}
    state = {}
    for key, value in model.state_dict().items():
        if key.startswith("backbone.layers."):
            layer, name = key.removeprefix("backbone.layers.").split(".", 1)
            state[f"blocks_2d.blocks_2d.{inverse[layer]}.{name}"] = value
        elif key.startswith("encoder."):
            state["recurrent_block." + key.removeprefix("encoder.")] = value
        else:
            state["output_layer." + key.removeprefix("output.")] = value
    return state


def test_legacy_import(tmp_path: Path) -> None:
    # The layer names of PERO's VGG_LSTM_B64_L17_S4_CB4 (checked against a real checkpoint).
    assert sorted(_legacy_layer_names(ModelConfig())) == sorted(
        ["0", "2", "6", "8", "12", "14", "16", "20.0", "20.2", "21"]
    )
    torch.manual_seed(0)
    vocabulary = Vocabulary(list("abc"))
    source = build_ctc_model(ModelConfig(), CharTokenizer(vocabulary, LayoutKind.CTC))
    state = _legacy_state(source)
    target = build_ctc_model(ModelConfig(), CharTokenizer(vocabulary, LayoutKind.CTC))
    import_legacy_state_dict(target, state)
    expected, actual = source.state_dict(), target.state_dict()
    assert expected.keys() == actual.keys() and all(torch.equal(expected[k], actual[k]) for k in expected)
    with pytest.raises(ValueError, match="unexpected legacy parameter"):
        import_legacy_state_dict(target, {**state, "extra.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="default model config"):
        import_legacy_state_dict(
            build_ctc_model(tiny_config().model, CharTokenizer(vocabulary, "ctc")), state
        )

    engine = tmp_path / "ocr_engine.json"
    weights = tmp_path / "checkpoint_1.pth"
    engine.write_text(
        json.dumps(
            {
                "net_name": "VGG_LSTM_B64_L17_S4_CB4",
                "line_px_height": 40,
                "line_vertical_scale": 1.2,
                "characters": list("abc"),
            }
        )
    )
    torch.save(state, weights)
    output = tmp_path / "imported.pt"
    text = ["-o", "text.normalization=identity", "-o", "text.unknown=replace", "-o", "text.unknown_symbol=c"]
    assert main(["model", "import-legacy", str(engine), str(weights), "--output", str(output), *text]) == 0
    loaded = load_checkpoint(output)
    assert loaded.config.preprocessing.line_height == 40 and loaded.config.crop.vertical_scale == 1.2
    assert loaded.config.text.normalization == "identity"
    assert (loaded.tokenizer.normalization, loaded.tokenizer.unknown) == ("identity", "replace")
    assert loaded.tokenizer.encode("ax").ids == (0, 2)  # the unknown x becomes c
    assert loaded.tokenizer.vocabulary == vocabulary
    engine.write_text(json.dumps({"net_name": "OTHER", "characters": ["a"]}))
    assert main(["model", "import-legacy", str(engine), str(weights), "--output", str(output)]) == 2
