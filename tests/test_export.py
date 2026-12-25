"""Inference bundles and PERO OCR export: format, parity of the exported network with the native model,
compatibility checks, the engine-layout recognizer, the CLI, and (with ``PERO_OCR_PYTHON`` pointing to the
Python of a pero-ocr 0.8.0 install) the unmodified PERO engine itself."""

from __future__ import annotations

import json
import os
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
from pero_training.models import build_ctc_model, greedy_decode, save_checkpoint
from pero_training.models.bundle import load_bundle, load_model, save_bundle
from pero_training.models.checkpoint import CheckpointError
from pero_training.models.pero import (
    ExportError,
    PeroEngineRecognizer,
    engine_input,
    export_pero_engine,
    pero_compatibility,
)
from pero_training.models.pero_network import network_from_bundle, read_safetensors
from pero_training.testing.datasets import rendered_units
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
    tokenizer = CharTokenizer(Vocabulary(sorted(set(ALPHABET + " "))), LayoutKind.CTC)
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pero_network_equals_the_native_model(tmp_path: Path, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    config, tokenizer, model = _model()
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


# The unmodified PERO OCR engine ---------------------------------------------------------------------------

PERO_PYTHON = os.environ.get("PERO_OCR_PYTHON")
RUNNER = Path(__file__).parent / "pero_engine" / "run_engine.py"


def _run_engine(
    engine: Path, crops: list[np.ndarray], output: Path, single: bool, device: str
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
    run = subprocess.run(command, check=True, capture_output=True, text=True)
    result = np.load(output)
    data = json.loads(str(result["transcripts"]))
    data["logits"] = [result[f"logits_{n}"] for n in range(len(crops))]
    data["stderr"] = run.stderr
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
