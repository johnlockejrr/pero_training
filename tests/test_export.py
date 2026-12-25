"""Inference bundles and PERO OCR export: format, parity of the exported network with the native model,
compatibility checks, the engine-layout recognizer, the CLI, and (with ``PERO_OCR_PYTHON`` pointing to the
Python of a pero-ocr 0.8.0 install) the unmodified PERO engine itself."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from lightning_fabric import Fabric

from pero_training.augment import model_input
from pero_training.cli import main
from pero_training.config import Config, load_config
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.evaluation import EvaluationSettings, Prediction, evaluate_predictions
from pero_training.models import (
    EncoderDecoderModel,
    EncoderDecoderRecognizer,
    build_ctc_model,
    build_model,
    greedy_decode,
    save_checkpoint,
)
from pero_training.models.bundle import load_bundle, load_model, save_bundle
from pero_training.models.checkpoint import CheckpointError
from pero_training.models.pero import (
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_MAX_STEPS,
    TRANSFORMER_MIN_WIDTH,
    ExportError,
    PeroEngineRecognizer,
    PeroTransformerEngineRecognizer,
    centred_input,
    engine_input,
    export_pero_engine,
    load_engine,
    max_input_width,
    network_from_model,
    pero_compatibility,
)
from pero_training.models.pero_network import network_from_bundle, read_safetensors
from pero_training.testing.datasets import rendered_units
from pero_training.text.normalization import NormalizationPolicy
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary
from pero_training.training import Trainer

ALPHABET = "abcdeklmnorstx"
TINY = [
    "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 2]}, {channels: 16, convs: 1, pool: [2, 2]},"
    " {channels: 16, convs: 1, pool: [2, 1]}]",
    "model.encoder.hidden=16",
    "model.encoder.layers=1",
    "model.encoder.scales=3",
    "preprocessing.line_height=24",
    "crop.height=24",
]


def _model(*overrides: str) -> tuple[Config, CharTokenizer, Any]:
    torch.manual_seed(0)
    config = load_config(None, [*TINY, *overrides])
    vocabulary = Vocabulary(sorted(set(ALPHABET + " ")))
    tokenizer = CharTokenizer(vocabulary, LayoutKind.CTC, NormalizationPolicy(config.text.normalization))
    model = build_ctc_model(config.model, tokenizer).eval()
    with torch.no_grad():  # nontrivial batch-norm statistics
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 1.5)
    return config, tokenizer, model


@pytest.fixture(scope="module")
def lines() -> list[Any]:
    """Rendered line records (uint8 crops of 24 rows, various widths)."""
    from pero_training.data.records import decode_image, record_from_metadata

    ((_, records, _),) = rendered_units(12, height=24, seed=3, split="test", name="fx")
    return [record_from_metadata(metadata, decode_image(image)) for metadata, image in records]


def test_bundle_round_trip_and_checks(tmp_path: Path, lines: list[Any]) -> None:
    config, tokenizer, model = _model()
    save_bundle(tmp_path / "bundle", config, tokenizer, model, {"step": 7})
    data = json.loads((tmp_path / "bundle/bundle.json").read_text())
    assert set(data["config"]) == {"model", "preprocessing", "text", "crop"} and data["info"] == {"step": 7}
    loaded = load_model(tmp_path / "bundle")
    assert loaded.config.model == config.model and loaded.tokenizer.to_dict() == tokenizer.to_dict()
    batch = model_input(LineCollator(24)(lines), "cpu")
    with torch.no_grad():
        expected = model(batch.images, batch.context_widths()).logits
        assert torch.equal(loaded.model.eval()(batch.images, batch.context_widths()).logits, expected)
    # A checkpoint and its bundle are interchangeable for inference.
    save_checkpoint(tmp_path / "model.pt", config, tokenizer, model)
    assert isinstance(load_model(tmp_path / "model.pt").model, type(model))
    # Corrupted weights and foreign directories are rejected.
    weights = tmp_path / "bundle/model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\0")
    with pytest.raises(CheckpointError, match="checksum"):
        load_bundle(tmp_path / "bundle")
    with pytest.raises(CheckpointError, match="cannot read bundle"):
        load_bundle(tmp_path)


JIT = hasattr(torch.jit, "script")
needs_jit = pytest.mark.skipif(not JIT, reason="needs a torch with TorchScript (< 2.16)")


ENCODERS = {
    "lstm": [],
    "gru": ["model.encoder.cell=gru"],
    "no_final": ["model.encoder.final_layers=0", "model.encoder.scales=4"],
    "identity": ["model.encoder.type=none"],
}


@pytest.mark.parametrize("encoder", list(ENCODERS))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pero_network_equals_the_native_model(tmp_path: Path, device: str, encoder: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    config, tokenizer, model = _model(*ENCODERS[encoder])
    save_bundle(tmp_path, config, tokenizer, model)
    network = network_from_bundle(tmp_path).to(device)
    native = model.to(device)
    for width in (1, 31, 32, 95, 200, 333):  # engine input widths: multiples of 32, plus 64
        x = engine_input(torch.rand(3, 3, 24, width, device=device), 24)
        with torch.no_grad():
            exported = network(x)
            reference = native(x, torch.full((3,), x.shape[3])).logits.transpose(1, 2)
        assert exported.shape == (3, len(ALPHABET) + 2, x.shape[3] // 4)
        tolerance = 1e-5 if device == "cpu" else 1e-3  # cuDNN algorithms differ between the two graphs
        assert torch.allclose(exported, reference, atol=tolerance), (
            width,
            (exported - reference).abs().max(),
        )


def test_safetensors_reader_matches_the_library(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    tensors = {
        "f": torch.randn(3, 4),
        "h": torch.randn(5).half(),
        "b": torch.randn(2, 2).bfloat16(),
        "i": torch.tensor(7),
        "e": torch.empty(0, 3),
    }
    save_file(tensors, str(tmp_path / "t.safetensors"))
    ours, theirs = read_safetensors(tmp_path / "t.safetensors"), load_file(str(tmp_path / "t.safetensors"))
    assert ours.keys() == theirs.keys()
    assert all(torch.equal(ours[k], theirs[k]) and ours[k].dtype == theirs[k].dtype for k in ours)


@needs_jit
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torchscript_export(tmp_path: Path, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    config, tokenizer, model = _model()
    export_pero_engine(tmp_path, config, tokenizer, model)
    engine = json.loads((tmp_path / "ocr_engine.json").read_text())
    assert engine["characters"] == list(tokenizer.vocabulary.symbols) and engine["line_px_height"] == 24
    assert engine["line_vertical_scale"] == config.crop.vertical_scale and engine["checkpoint"] == "model.pt"
    meta = engine["pero_training"]
    assert meta["text"] == config.text.model_dump(mode="json") and meta["cropper"] == "curved-arc@1"
    assert meta["page_parser"] == {"LINE_CROPPER": {"LINE_HEIGHT": 24, "LINE_SCALE": 1.15, "INTERP": 2}}
    suffix = ".cpu" if device == "cpu" else ""
    scripted = torch.jit.load(str(tmp_path / f"model.pt{suffix}"), map_location=device)
    network = network_from_bundle(tmp_path).to(device)
    x = engine_input(torch.rand(2, 3, 24, 150, device=device), 24)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            torch.backends.cudnn.allow_tf32 = False
            try:
                assert torch.allclose(scripted(x), network(x), atol=1e-5)
            finally:
                torch.backends.cudnn.allow_tf32 = True
    # On the GPU, model.pt keeps cuDNN's weight layout: no repacking of the recurrent weights per call.
    assert not [w for w in caught if "contiguous" in str(w.message)]


def test_export_without_torchscript_needs_another_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, tokenizer, model = _model()
    monkeypatch.delattr(torch.jit, "script", raising=False)
    with pytest.raises(ExportError, match="no TorchScript"):
        export_pero_engine(tmp_path, config, tokenizer, model)
    # The TorchScript file written by another interpreter (here: this one, in a subprocess).
    if JIT:
        export_pero_engine(tmp_path, config, tokenizer, model, python=sys.executable)
        engine = json.loads((tmp_path / "ocr_engine.json").read_text())
        device = engine["pero_training"]["checkpoint_scripted_on"]
        assert device == ("cuda" if torch.cuda.is_available() else "cpu")
        same = (tmp_path / "model.pt.cpu").read_bytes() == (tmp_path / "model.pt").read_bytes()
        assert same == (device == "cpu")
    else:
        with pytest.raises(ExportError, match="failed"):
            export_pero_engine(tmp_path, config, tokenizer, model, python=sys.executable)


def test_incompatible_configs_are_not_exported(tmp_path: Path) -> None:
    assert pero_compatibility(_model()[0]) == []
    stride8 = (
        "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 4]}, {channels: 8, convs: 1, pool: [2, 2]}]"
    )
    cases = {
        stride8: "stride 8",
        "model.encoder.scales=5": "multiples of 16",
        "preprocessing.channel_order=rgb": "bgr",
        "crop.mode=ascender": "line_height only",
        "crop.smoothing_sigma=1.0": "smoothing_sigma",
        "crop.height=48": "crop.height 48",
    }
    for override, message in cases.items():
        config, tokenizer, model = _model(override)
        problems = pero_compatibility(config)
        assert len(problems) == 1 and message in problems[0], (override, problems)
        with pytest.raises(ExportError, match="cannot be exported"):
            export_pero_engine(tmp_path / "x", config, tokenizer, model)


@needs_jit
def test_engine_recognizer_runs_exported_engines(tmp_path: Path, lines: list[Any]) -> None:
    config, tokenizer, model = _model()
    export_pero_engine(tmp_path, config, tokenizer, model)
    recognizer = PeroEngineRecognizer.load(tmp_path / "ocr_engine.json")
    batch = model_input(LineCollator(24)(lines), "cpu")
    predictions = recognizer(batch)
    # The engine decodes all frames of its padded input: the same as decoding the native model's logits
    # on the engine input over all frames.
    with torch.no_grad():
        x = engine_input(batch.images, 24)
        output = model(x, torch.full((len(lines),), x.shape[3]))
    expected = [tokenizer.decode(line.ids) for line in greedy_decode(output)]
    assert [p.text for p in predictions] == expected


def test_cli_export_and_evaluate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config, tokenizer, model = _model()
    writer = ShardedLmdbWriter(tmp_path / "data", "png")
    write_units(rendered_units(6, height=24, seed=1, split="test"), writer)
    writer.close({})
    save_checkpoint(tmp_path / "model.pt", config, tokenizer, model)

    def export(source: str, output: str, *options: str) -> int:
        return main(["model", "export", str(tmp_path / source), "--output", str(tmp_path / output), *options])

    assert export("model.pt", "bundle") == 0
    sources = ["model.pt", "bundle"]
    pero = export("bundle", "pero", "--format", "pero-ocr")
    if JIT:
        assert pero == 0
        sources += ["pero", "pero/ocr_engine.json"]
    else:
        assert pero == 2 and "no TorchScript" in capsys.readouterr().err
    capsys.readouterr()
    for source in sources:
        output = tmp_path / f"eval_{source.replace('/', '_')}"
        command = [
            "evaluate",
            "model",
            str(tmp_path / source),
            str(tmp_path / "data"),
            "--output",
            str(output),
        ]
        assert main([*command, "--device", "cpu", "--workers", "0", "-o", "evaluation.examples=0"]) == 0
        assert json.loads(capsys.readouterr().out)["evaluated"] == 6
    bad = load_config(None, [*TINY, "preprocessing.channel_order=rgb"])
    save_checkpoint(tmp_path / "rgb.pt", bad, tokenizer, build_ctc_model(bad.model, tokenizer))
    assert export("rgb.pt", "r", "--format", "pero-ocr") == 2
    assert "channel_order" in capsys.readouterr().err


def test_exports_never_mix_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, tokenizer, model = _model()
    save_bundle(tmp_path / "a", config, tokenizer, model)
    with pytest.raises(CheckpointError, match="not an empty directory"):
        save_bundle(tmp_path / "a", config, tokenizer, model)
    with pytest.raises(CheckpointError, match="not an empty directory"):
        export_pero_engine(tmp_path / "a", config, tokenizer, model, python=sys.executable)
    # A failure while writing TorchScript leaves neither the target nor staging files behind.
    with pytest.raises(ExportError, match="failed"):
        export_pero_engine(tmp_path / "b", config, tokenizer, model, python="/bin/false")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a"]
    (tmp_path / "empty").mkdir()
    save_bundle(tmp_path / "empty", config, tokenizer, model)  # an empty directory is fine
    assert (tmp_path / "empty/bundle.json").exists()


def _wide_batch(width: int) -> Any:
    from pero_training.contracts import LineRecord

    rng = np.random.default_rng(0)
    records = [
        LineRecord("wide", rng.integers(0, 256, (24, width, 3), dtype=np.uint8), "a"),
        LineRecord("short", rng.integers(0, 256, (24, 100, 3), dtype=np.uint8), "b"),
    ]
    return model_input(LineCollator(24)(records), "cpu")


def test_presets_handle_lines_above_the_engine_width_cap(tmp_path: Path) -> None:
    config, tokenizer, model = _model()
    network = network_from_model(config, model)
    symbols = tokenizer.vocabulary.symbols
    cap = max_input_width()  # 3840 px of padded input for the engine's default batch size 8
    batch = _wide_batch(cap)  # padded: 32 + 3840 (multiple of 32) + 32 > cap
    capped = PeroEngineRecognizer(network, symbols, 24, max_width=cap)
    unbounded = PeroEngineRecognizer(network, symbols, 24)
    assert capped.logits(batch).shape[2] == cap // 4 and capped.truncated == 1  # only the wide line
    assert unbounded.logits(batch).shape[2] == (cap + 64) // 4 and unbounded.truncated == 0
    assert len(capped(batch)) == 2 and capped.truncated == 2  # counted per call
    assert max_input_width(4) == 1920


def test_evaluation_settings_are_enforced_and_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, tokenizer, model = _model("text.normalization=identity")
    writer = ShardedLmdbWriter(tmp_path / "data", "png")
    write_units(rendered_units(4, height=24, seed=1, split="test"), writer)
    writer.close({})
    save_checkpoint(tmp_path / "model.pt", config, tokenizer, model)

    def evaluate(source: str, output: str, *options: str) -> int:
        command = ["evaluate", "model", str(tmp_path / source), str(tmp_path / "data"), "--output"]
        command += [
            str(tmp_path / output),
            "--device",
            "cpu",
            "--workers",
            "0",
            "-o",
            "evaluation.examples=0",
        ]
        return main([*command, *options])

    def inference(output: str) -> dict[str, Any]:
        return dict(json.loads((tmp_path / output / "metrics.json").read_text())["inference"])

    # Checkpoints: native by default (with any precision), PERO presets in fp32 only.
    assert evaluate("model.pt", "e1", "--precision", "bf16") == 0
    assert inference("e1")["preset"] == "native" and inference("e1")["precision"] == "bf16"
    assert evaluate("model.pt", "e2", "--preset", "pero-unbounded") == 0
    assert inference("e2") == {
        "preset": "pero-unbounded",
        "precision": "fp32",
        "channel_order": "bgr",
        "normalization_source": "model",
        "input": inference("e2")["input"],
        "max_input_width": None,
        "truncated_lines": 0,
    }
    assert evaluate("model.pt", "e3", "--preset", "pero-0.8.0", "--pero-batch-size", "2") == 0
    assert inference("e3")["max_input_width"] == 960
    capsys.readouterr()
    assert evaluate("model.pt", "x", "--preset", "pero-0.8.0", "--precision", "bf16") == 2
    assert "fp32" in capsys.readouterr().err
    assert evaluate("model.pt", "x", "--pero-batch-size", "4") == 2
    if not JIT:
        return
    export_pero_engine(tmp_path / "engine", config, tokenizer, model)
    engine = "engine/ocr_engine.json"
    # Engines: PERO presets only, fp32, BGR, and the model's normalization.
    assert evaluate(engine, "e4") == 0
    metrics = json.loads((tmp_path / "e4/metrics.json").read_text())
    assert metrics["normalization"] == "identity" and inference("e4")["preset"] == "pero-0.8.0"
    assert inference("e4")["max_input_width"] == 3840 and inference("e4")["normalization_source"] == "model"
    capsys.readouterr()
    for options, message in (
        (["--precision", "bf16"], "fp32"),
        (["--preset", "native"], "pero-\\* preset"),
        (["-o", "preprocessing.channel_order=rgb"], "BGR"),
        (["-o", "text.normalization=nfc"], "normalizes text as identity"),
    ):
        assert evaluate(engine, "x", *options) == 2, options
        assert re.search(message, capsys.readouterr().err), options
    # An engine exported elsewhere (no pero_training metadata) takes normalization from -c/-o.
    data = json.loads((tmp_path / engine).read_text())
    del data["pero_training"]
    (tmp_path / engine).write_text(json.dumps(data))
    assert evaluate(engine, "e5") == 0
    assert json.loads((tmp_path / "e5/metrics.json").read_text())["normalization"] == "nfc"
    assert inference("e5")["normalization_source"].startswith("evaluation config")
    # Engines needing a writing-style embedding input are not supported.
    (tmp_path / engine).write_text(json.dumps({**data, "embed_num": 4}))
    assert evaluate(engine, "x") == 2 and "embedding" in capsys.readouterr().err


# The unmodified PERO OCR engine ---------------------------------------------------------------------------

PERO_PYTHON = os.environ.get("PERO_OCR_PYTHON")
RUNNER = Path(__file__).parent / "pero_engine" / "run_engine.py"


def _run_engine(
    engine: Path, crops: list[np.ndarray], output: Path, single: bool, device: str, transformer: bool = False
) -> dict[str, Any]:
    np.savez(output.with_suffix(".in.npz"), **{f"line_{n}": crop for n, crop in enumerate(crops)})
    command = [
        str(PERO_PYTHON),
        "-I",
        str(RUNNER),
        str(engine),
        str(output.with_suffix(".in.npz")),
        str(output),
    ]
    command += ["--device", device, "--no-tf32", *(["--single"] if single else [])]
    command += ["--transformer"] if transformer else []
    run = subprocess.run(command, check=True, capture_output=True, text=True)
    result = np.load(output)
    data = json.loads(str(result["transcripts"]))
    data["logits"] = [result[f"logits_{n}"] for n in range(len(crops))]
    data["stderr"], data["stdout"] = run.stderr, run.stdout
    return dict(data)


def _pero_has_cuda() -> bool:
    if not PERO_PYTHON or not torch.cuda.is_available():
        return False
    probe = [str(PERO_PYTHON), "-I", "-c", "import torch; print(torch.cuda.is_available())"]
    return subprocess.run(probe, capture_output=True, text=True).stdout.strip() == "True"


@pytest.mark.skipif(not PERO_PYTHON, reason="set PERO_OCR_PYTHON to the Python of a pero-ocr 0.8.0 install")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_freshly_trained_model_runs_in_unmodified_pero_ocr(tmp_path: Path, device: str) -> None:
    if device == "cuda" and not _pero_has_cuda():
        pytest.skip("needs a CUDA GPU and a pero-ocr environment with CUDA torch")
    # Train a model briefly with the trainer, export it and run it in the PERO engine.
    writer = ShardedLmdbWriter(tmp_path / "data", "png")
    write_units(
        rendered_units(32, height=24, seed=0, split="train", name="tr")
        + rendered_units(8, height=24, seed=9, split="val", name="va"),
        writer,
    )
    writer.close({})
    (tmp_path / "vocab.json").write_text(json.dumps(sorted(set(ALPHABET + " "))))
    config = load_config(
        None,
        [
            *TINY,
            f"data.datasets=[{{name: d, path: {tmp_path / 'data'}, validation_splits: [val]}}]",
            f"training.vocabulary={tmp_path / 'vocab.json'}",
            "data.max_samples=8",
            "data.pool_size=8",
            "data.workers=0",
            "training.accelerator=cpu",
            "training.steps=20",
            "training.eval_every=20",
            "evaluation.examples=0",
        ],
    )
    Trainer(config, tmp_path / "run", Fabric(accelerator="cpu", devices=1)).fit()
    assert (
        main(
            [
                "model",
                "export",
                str(tmp_path / "run/checkpoints/latest.pt"),
                "--format",
                "pero-ocr",
                "--output",
                str(tmp_path / "engine"),
                "--python",
                str(PERO_PYTHON),
            ]
        )
        == 0
    )
    engine = tmp_path / "engine/ocr_engine.json"
    dataset = LineDataset(tmp_path / "data")
    val = [i for i in range(len(dataset)) if dataset.metadata(i)["split"] == "val"]
    collate = LineCollator(24)
    batches = [model_input(collate([dataset[i]]), "cpu") for i in val]
    crops = [
        (b.images[0, :, :, : b.placements[0].context_width] * 255).round().byte().permute(1, 2, 0).numpy()
        for b in batches
    ]
    # Line by line: the engine's logits and transcripts equal those of the engine-layout recognizer.
    single = _run_engine(engine, crops, tmp_path / "single.npz", single=True, device=device)
    assert "contiguous" not in single["stderr"]  # on the GPU: model.pt keeps cuDNN's weight layout
    assert single["version"] == "0.8.0"
    # The reference: the network rebuilt from the bundle in this process (eager, no TorchScript).
    network = network_from_bundle(tmp_path / "engine")
    recognizer = PeroEngineRecognizer(network, json.loads(engine.read_text())["characters"], 24)
    for batch, text, logits in zip(batches, single["transcripts"], single["logits"], strict=True):
        ours = recognizer.logits(batch)[0].transpose(0, 1).numpy()
        assert ours.shape == logits.shape
        assert np.allclose(ours, logits, atol=1e-4)
        assert recognizer(batch)[0].text == text
    # Batched as the engine does it: transcripts of every line, scored by the shared evaluator.
    batched = _run_engine(engine, crops, tmp_path / "batched.npz", single=False, device=device)
    predictions = {
        dataset.metadata(i)["line_id"]: Prediction(t)
        for i, t in zip(val, batched["transcripts"], strict=True)
    }
    evaluation = evaluate_predictions(dataset, predictions, np.array(val), EvaluationSettings())
    assert len(evaluation.lines) == len(val) and not any(line.missing for line in evaluation.lines)


@pytest.mark.skipif(not PERO_PYTHON, reason="set PERO_OCR_PYTHON to the Python of a pero-ocr 0.8.0 install")
def test_width_cap_matches_the_engine(tmp_path: Path) -> None:
    config, tokenizer, model = _model()
    export_pero_engine(tmp_path / "engine", config, tokenizer, model, python=PERO_PYTHON)
    batch = _wide_batch(max_input_width() + 100)
    crops = [
        (batch.images[i, :, :, : batch.placements[i].context_width] * 255)
        .round()
        .byte()
        .permute(1, 2, 0)
        .numpy()
        for i in range(2)
    ]
    pero = _run_engine(tmp_path / "engine/ocr_engine.json", crops[:1], tmp_path / "wide.npz", True, "cpu")
    assert "Cropping from" in pero["stdout"]  # the engine truncates the line, with a warning
    network = network_from_bundle(tmp_path / "engine")
    symbols = tokenizer.vocabulary.symbols
    capped = PeroEngineRecognizer(network, symbols, 24, max_width=max_input_width())
    single = model_input(LineCollator(24)(_records(crops[:1])), "cpu")
    ours = capped.logits(single)[0].transpose(0, 1).numpy()
    assert ours.shape == pero["logits"][0].shape == (max_input_width() // 4, len(symbols) + 1)
    assert np.allclose(ours, pero["logits"][0], atol=1e-4) and capped.truncated == 1
    unbounded = PeroEngineRecognizer(network, symbols, 24).logits(single)
    assert unbounded.shape[2] > ours.shape[0]  # pero-unbounded reads the whole line


def _records(crops: list[np.ndarray]) -> list[Any]:
    from pero_training.contracts import LineRecord

    return [LineRecord(f"l{n}", crop, "") for n, crop in enumerate(crops)]


@pytest.mark.skipif(not PERO_PYTHON, reason="set PERO_OCR_PYTHON to the Python of a pero-ocr 0.8.0 install")
@pytest.mark.parametrize("radius", [None, 1500.0])
def test_crops_resemble_pero_page_crops(tmp_path: Path, radius: float | None) -> None:
    """Our cropper and PERO's on the same page image and baselines: the same vertical geometry (row
    profiles: baseline position and scale), and widths that differ by PERO's sampling density (LINE_HEIGHT
    / scaled height columns per page pixel, ours (height - 1) / ...: ~1/47 wider). Not pixel-exact: PERO
    also shears curved lines (docs/export.md)."""
    import cv2

    from pero_training.config import CropConfig
    from pero_training.prepare.cropper import LineCropper
    from pero_training.prepare.page_xml import parse_page_xml
    from pero_training.testing.pages import write_page

    write_page(
        tmp_path, "page", ["a line of text here", "another line, longer than the first"], radius=radius
    )
    script = Path(__file__).parent / "pero_engine" / "crop_pages.py"
    command = [str(PERO_PYTHON), "-I", str(script), "48", "1.15", "2", str(tmp_path / "pero.npz")]
    subprocess.run([*command, str(tmp_path / "page.xml"), str(tmp_path / "page.png")], check=True)
    pero = np.load(tmp_path / "pero.npz")
    image = cv2.imread(str(tmp_path / "page.png"))
    cropper = LineCropper(CropConfig())
    page = parse_page_xml(tmp_path / "page.xml")
    assert len(page.lines) == len(pero.files) == 2
    for line in page.lines:
        ours = cropper.crop(image, line).image.astype(np.float32)
        theirs = pero[next(key for key in pero.files if key.endswith("/" + line.line_id))].astype(np.float32)
        assert ours.shape[0] == theirs.shape[0] == 48
        assert abs(theirs.shape[1] / ours.shape[1] - 48 / 47) < 0.02, (ours.shape, theirs.shape)
        profile_ours, profile_theirs = 255 - ours.mean(axis=(1, 2)), 255 - theirs.mean(axis=(1, 2))
        correlation = np.corrcoef(profile_ours, profile_theirs)[0, 1]
        assert correlation > 0.99, correlation  # 0.998+ measured; a wrong LINE_SCALE gives < 0.93
        # The ink's centre of mass lies on the same row.
        rows = np.arange(48)
        centre = [(rows * p).sum() / p.sum() for p in (profile_ours, profile_theirs)]
        assert abs(centre[0] - centre[1]) < 0.5, centre


# Encoder–decoder models and the Transformer engine ------------------------------------------------------

SEQ = [
    "model.type=encoder_decoder",
    "model.encoder={type: transformer, dim: 32, heads: 4, layers: 2, ff: 64}",
    "model.decoder={dim: 32, heads: 4, layers: 2, ff: 64}",
]


def _seq_model(*overrides: str) -> tuple[Config, CharTokenizer, EncoderDecoderModel]:
    torch.manual_seed(0)
    config = load_config(None, [*TINY, *SEQ, *overrides])
    vocabulary = Vocabulary(sorted(set(ALPHABET + " ")))
    tokenizer = CharTokenizer(
        vocabulary, LayoutKind.AUTOREGRESSIVE, NormalizationPolicy(config.text.normalization)
    )
    model = build_model(config.model, tokenizer).eval()
    assert isinstance(model, EncoderDecoderModel)
    with torch.no_grad():  # nontrivial batch-norm statistics
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 1.5)
    return config, tokenizer, model


def _crops(batch: Any) -> list[np.ndarray]:
    """uint8 BGR crops ``[H, W, 3]`` of the samples of a float batch."""
    return [
        (batch.images[i, :, :, : p.context_width] * 255).round().byte().permute(1, 2, 0).numpy()
        for i, p in enumerate(batch.placements)
    ]


@pytest.mark.parametrize("encoder", ["transformer", "none"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pero_encoder_decoder_network_equals_the_native_model(
    tmp_path: Path, lines: list[Any], device: str, encoder: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    config, tokenizer, model = _seq_model(*(["model.encoder={type: none}"] if encoder == "none" else []))
    save_bundle(tmp_path, config, tokenizer, model)
    network = network_from_bundle(tmp_path).to(device)
    native = model.to(device)
    batch = model_input(LineCollator(24)(lines), device)
    widths = batch.context_widths().to(device)
    # The engine's input: lines 32 px from the left, centred in 1088 px when narrower.
    x = centred_input(engine_input(batch.images, 24))
    assert x.shape[3] == TRANSFORMER_MIN_WIDTH
    prefix = torch.tensor([[len(ALPHABET) + 1, 0, 3, 5]], device=device).repeat(len(lines), 1)
    tolerance = 1e-5 if device == "cpu" else 1e-3
    with torch.no_grad():
        encoded = network.adapt(network.encode(x))
        memory = native.encode(batch.images, widths)
        for length in (1, 2, 4):
            exported = network.decode_step(encoded, prefix[:, :length])
            reference = native.decode(memory, prefix[:, :length])[:, -1]
            assert torch.isinf(exported[:, -1]).all()  # padding is never produced
            assert torch.allclose(exported[:, :-1], reference[:, :-1], atol=tolerance)
    # Greedy transcripts as the engine decodes them (up to 210 tokens) equal native greedy decoding.
    ours = PeroTransformerEngineRecognizer(network, tokenizer.vocabulary.symbols, 24, device)(batch)
    expected = EncoderDecoderRecognizer(native, tokenizer, max_length=TRANSFORMER_MAX_STEPS)(batch)
    assert [p.text for p in ours] == [p.text for p in expected]


def test_encoder_decoder_compatibility() -> None:
    assert pero_compatibility(_seq_model()[0]) == []
    recurrent = load_config(None, [*TINY, "model.type=encoder_decoder"])  # a recurrent encoder
    assert "supports transformer and none" in " ".join(pero_compatibility(recurrent))
    ctc = load_config(None, [*TINY, "model.encoder={type: transformer, dim: 32, heads: 4}"])
    assert "CTC export supports multiscale_rnn and none" in " ".join(pero_compatibility(ctc))


def test_transformer_presets_apply_the_engine_limits() -> None:
    config, tokenizer, model = _seq_model()
    network = network_from_model(config, model)
    symbols = tokenizer.vocabulary.symbols
    cap = max_input_width(TRANSFORMER_BATCH_SIZE)  # 7680 px for the Transformer engine's batch size 16
    batch = _wide_batch(cap)
    capped = PeroTransformerEngineRecognizer(network, symbols, 24, max_width=cap, max_steps=3)
    predictions = capped(batch)
    assert capped.truncated == 1 and all(len(p.text) <= 3 for p in predictions)
    assert capped.unterminated == sum(len(p.text) == 3 for p in predictions)
    unbounded = PeroTransformerEngineRecognizer(network, symbols, 24, max_steps=500)
    unbounded(batch)
    assert unbounded.truncated == 0


@needs_jit
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_encoder_decoder_torchscript_export(tmp_path: Path, lines: list[Any], device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    config, tokenizer, model = _seq_model()
    export_pero_engine(tmp_path, config, tokenizer, model)
    engine = json.loads((tmp_path / "ocr_engine.json").read_text())
    assert engine["exported"] is True and engine["characters"] == list(tokenizer.vocabulary.symbols)
    meta = engine["pero_training"]
    assert meta["model_type"] == "encoder_decoder"
    assert meta["page_parser"]["OCR"] == {"METHOD": "pytorch_ocr-transformer"}
    recognizer = load_engine(tmp_path / "ocr_engine.json", device)
    assert isinstance(recognizer, PeroTransformerEngineRecognizer)
    batch = model_input(LineCollator(24)(lines), device)
    expected = EncoderDecoderRecognizer(model.to(device), tokenizer, max_length=TRANSFORMER_MAX_STEPS)(batch)
    assert [p.text for p in recognizer(batch)] == [p.text for p in expected]
    with pytest.raises(CheckpointError, match="not a CTC engine"):
        PeroEngineRecognizer.load(tmp_path / "ocr_engine.json")


def test_lines_without_visual_tokens_end_at_once() -> None:
    # Crops narrower than half the stride (4) have no visual token: natively they decode to no text, and
    # the engine network must end them at once too instead of reading a dummy token.
    config, tokenizer, model = _seq_model()
    network = network_from_model(config, model)
    rng = np.random.default_rng(0)
    crops = [rng.integers(1, 255, (24, width, 3), dtype=np.uint8) for width in (1, 2, 40)]
    batch = model_input(LineCollator(24)(_records(crops)), "cpu")
    native = EncoderDecoderRecognizer(model, tokenizer, max_length=TRANSFORMER_MAX_STEPS)(batch)
    engine = PeroTransformerEngineRecognizer(network, tokenizer.vocabulary.symbols, 24)(batch)
    assert [p.text for p in native][:2] == ["", ""]
    assert [p.text for p in engine] == [p.text for p in native]
    with torch.no_grad():
        encoded = network.encode(centred_input(engine_input(batch.images, 24)))
        boundary = torch.full((3, 1), len(ALPHABET) + 1)
        logits = network.decode_step(encoded, boundary)
    assert logits[:2].argmax(dim=1).tolist() == [len(ALPHABET) + 1] * 2
    assert torch.isinf(logits[:2]).sum() == 2 * (logits.shape[1] - 1)  # only the boundary is possible


@needs_jit
def test_engine_evaluation_limits(tmp_path: Path) -> None:
    config, tokenizer, model = _seq_model("model.decoder.max_length=7")
    export_pero_engine(tmp_path / "engine", config, tokenizer, model)
    writer = ShardedLmdbWriter(tmp_path / "data", "png")
    write_units(rendered_units(4, height=24, seed=1, split="test"), writer)
    writer.close({})

    def evaluate(engine: Path, output: str, preset: str) -> int:
        command = [
            "evaluate",
            "model",
            str(engine),
            str(tmp_path / "data"),
            "--output",
            str(tmp_path / output),
        ]
        command += ["--device", "cpu", "--workers", "0", "--preset", preset, "-o", "evaluation.examples=0"]
        return main(command)

    def inference(output: str) -> dict[str, Any]:
        return dict(json.loads((tmp_path / output / "metrics.json").read_text())["inference"])

    engine = tmp_path / "engine/ocr_engine.json"
    assert json.loads(engine.read_text())["pero_training"]["decoder_max_length"] == 7
    # pero-unbounded keeps the exported model's own token limit; pero-0.8.0 the engine's.
    assert evaluate(engine, "unbounded", "pero-unbounded") == 0
    assert inference("unbounded")["max_output_tokens"] == 7
    assert evaluate(engine, "engine", "pero-0.8.0") == 0
    assert inference("engine")["max_output_tokens"] == TRANSFORMER_MAX_STEPS
    assert "ignored_max_line_width" not in inference("engine")
    # An engine that splits long lines (max_line_width, legacy PERO Transformer engines) is refused by
    # pero-0.8.0, whose comparison would be misleading; pero-unbounded reads whole lines and says so.
    data = json.loads(engine.read_text())
    split = tmp_path / "engine/split.json"
    split.write_text(json.dumps({**data, "max_line_width": 1800}))
    assert evaluate(split, "refused", "pero-0.8.0") == 2 and not (tmp_path / "refused").exists()
    assert evaluate(split, "whole", "pero-unbounded") == 0
    assert inference("whole")["ignored_max_line_width"] == 1800


@pytest.mark.skipif(not PERO_PYTHON, reason="set PERO_OCR_PYTHON to the Python of a pero-ocr 0.8.0 install")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_freshly_trained_encoder_decoder_runs_in_unmodified_pero_ocr(tmp_path: Path, device: str) -> None:
    if device == "cuda" and not _pero_has_cuda():
        pytest.skip("needs a CUDA GPU and a pero-ocr environment with CUDA torch")
    writer = ShardedLmdbWriter(tmp_path / "data", "png")
    write_units(
        rendered_units(32, height=24, seed=0, split="train", name="tr")
        + rendered_units(8, height=24, seed=9, split="val", name="va"),
        writer,
    )
    writer.close({})
    (tmp_path / "vocab.json").write_text(json.dumps(sorted(set(ALPHABET + " "))))
    config = load_config(
        None,
        [
            *TINY,
            *SEQ,
            f"data.datasets=[{{name: d, path: {tmp_path / 'data'}, validation_splits: [val]}}]",
            f"training.vocabulary={tmp_path / 'vocab.json'}",
            "data.max_samples=8",
            "data.pool_size=8",
            "data.workers=0",
            "training.accelerator=cpu",
            "training.steps=60",
            "training.eval_every=60",
            "training.schedule.warmup_steps=5",
            "training.optimizer.lr=0.003",
            "evaluation.examples=0",
        ],
    )
    Trainer(config, tmp_path / "run", Fabric(accelerator="cpu", devices=1)).fit()
    export = ["model", "export", str(tmp_path / "run/checkpoints/latest.pt"), "--format", "pero-ocr"]
    assert main([*export, "--output", str(tmp_path / "engine"), "--python", str(PERO_PYTHON)]) == 0
    engine = tmp_path / "engine/ocr_engine.json"
    dataset = LineDataset(tmp_path / "data")
    val = [i for i in range(len(dataset)) if dataset.metadata(i)["split"] == "val"]
    batch = model_input(LineCollator(24)([dataset[i] for i in val]), "cpu")
    crops = _crops(batch)
    loaded = load_model(tmp_path / "engine")  # the bundle written next to the engine
    model = loaded.model.eval()
    assert isinstance(model, EncoderDecoderModel)
    recognizer = EncoderDecoderRecognizer(model, loaded.tokenizer, max_length=TRANSFORMER_MAX_STEPS)
    native = [p.text for p in recognizer(batch)]
    assert any(native)  # the model reads something
    # Line by line and batched as the engine does it: the engine's transcripts equal native inference.
    single = _run_engine(engine, crops, tmp_path / "single.npz", True, device, transformer=True)
    batched = _run_engine(engine, crops, tmp_path / "batched.npz", False, device, transformer=True)
    assert single["version"] == "0.8.0"
    assert single["transcripts"] == native and batched["transcripts"] == native
    # The engine's logits for the produced tokens equal the native decoder's.
    boundary = len(loaded.tokenizer.vocabulary)
    for number, (text, logits) in enumerate(zip(native, single["logits"], strict=True)):
        tokens = torch.tensor([[boundary, *loaded.tokenizer.encode(text).ids]])
        with torch.no_grad():
            memory = model.encode(
                batch.images[number : number + 1], batch.context_widths()[number : number + 1]
            )
            reference = model.decode(memory, tokens)[0, : len(text)].numpy()
        assert logits.shape == reference.shape
        assert np.allclose(logits[:, :-1], reference[:, :-1], atol=1e-4)
    # Lines without visual tokens (narrower than half the stride) end at once in the engine too.
    narrow = [crops[0][:, :2].copy(), crops[1][:, :1].copy()]
    narrow_batch = model_input(LineCollator(24)(_records(narrow)), "cpu")
    assert [p.text for p in recognizer(narrow_batch)] == ["", ""]
    pero_narrow = _run_engine(engine, narrow, tmp_path / "narrow.npz", False, device, transformer=True)
    assert pero_narrow["transcripts"] == ["", ""]
