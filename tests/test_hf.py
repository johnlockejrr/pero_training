"""Hugging Face packaging (#15): save_pretrained / AutoModel.from_pretrained round trip, preprocessing and
recognition equal to the native model for every model type, the export CLI."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from transformers import AutoConfig, AutoModel

from pero_training.cli import main
from pero_training.config import load_config
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.hf import PeroOcrConfig, PeroOcrModel, PeroOcrProcessor, save_pretrained
from pero_training.models import build_model, build_recognizer, save_checkpoint
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary

BACKBONE = [
    "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 2]}, {channels: 16, convs: 1, pool: [2, 2]},"
    " {channels: 16, convs: 1, pool: [2, 1]}]",
    "preprocessing.line_height=24",
]
TYPES = {
    "ctc": [],
    "encoder_decoder": [
        "model.type=encoder_decoder",
        "model.encoder={type: transformer, dim: 16, heads: 2, layers: 1, ff: 32}",
        "model.decoder={dim: 16, heads: 2, layers: 1, ff: 32, max_length: 12}",
        "model.auxiliary_ctc={weight: 0.3}",
    ],
    "decoder_only": [
        "model.type=decoder_only",
        "model.encoder.type=none",
        "model.decoder={dim: 16, heads: 2, layers: 2, ff: 32, max_length: 12}",
        "preprocessing.channel_order=rgb",
    ],
}


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> LineDataset:
    root = tmp_path_factory.mktemp("hf")
    writer = ShardedLmdbWriter(root / "lines", "png")
    write_units(rendered_units(5, height=30, split="test"), writer)
    writer.close({})
    return LineDataset(root / "lines")


@pytest.mark.parametrize("kind", list(TYPES))
def test_round_trip_gives_the_native_results(kind: str, rendered: LineDataset, tmp_path: Path) -> None:
    config = load_config(None, [*BACKBONE, *TYPES[kind]])
    layout = LayoutKind.CTC if kind == "ctc" else LayoutKind.AUTOREGRESSIVE
    tokenizer = CharTokenizer(Vocabulary("abcdeklmnorstx "), layout)
    torch.manual_seed(0)
    model = build_model(config.model, tokenizer).eval()
    for parameter in model.parameters():  # a model that writes varied text
        parameter.data.add_(torch.randn_like(parameter) * 0.3)
    save_pretrained(tmp_path / "hf", config, tokenizer, model)
    assert {p.name for p in (tmp_path / "hf").iterdir()} >= {"config.json", "model.safetensors"}

    assert isinstance(AutoConfig.from_pretrained(tmp_path / "hf"), PeroOcrConfig)
    loaded = AutoModel.from_pretrained(tmp_path / "hf")
    assert isinstance(loaded, PeroOcrModel)
    assert all(torch.equal(v, loaded.ocr.state_dict()[k]) for k, v in model.state_dict().items())
    processor = PeroOcrProcessor.from_pretrained(tmp_path / "hf")
    assert processor.config.model == config.model and processor.tokenizer.to_dict() == tokenizer.to_dict()

    records = [rendered[i] for i in range(len(rendered))]
    rgb = [record.image[..., ::-1] for record in records]  # stored crops are BGR, without margins
    inputs = processor(rgb)
    native = LineCollator(24, config.preprocessing.channel_order)(records)
    assert torch.equal(inputs["pixel_values"], native.images.float() / 255)
    assert torch.equal(inputs["widths"], native.context_widths())
    assert torch.equal(
        processor([r.image for r in records], bgr=True)["pixel_values"], inputs["pixel_values"]
    )
    expected = build_recognizer(model, tokenizer)(
        dataclasses.replace(native, images=native.images.float() / 255)
    )
    texts = processor.batch_decode(loaded.transcribe(**inputs))
    assert texts == [p.text for p in expected] and any(texts)
    if kind != "ctc":
        tokens = torch.full((len(records), 3), model.boundary)
        out = loaded(**inputs, decoder_input_ids=tokens)
        assert torch.equal(out.logits, model(inputs["pixel_values"], inputs["widths"], tokens).logits)


def test_processor_accepts_pil_images_and_the_cli_exports(rendered: LineDataset, tmp_path: Path) -> None:
    from PIL import Image

    config = load_config(None, BACKBONE)
    tokenizer = CharTokenizer(Vocabulary("abcdeklmnorstx "), LayoutKind.CTC)
    model = build_model(config.model, tokenizer)
    processor = PeroOcrProcessor(config, tokenizer)
    image = rendered[0].image[..., ::-1]
    assert torch.equal(
        processor([Image.fromarray(np.ascontiguousarray(image))])["pixel_values"],
        processor([image])["pixel_values"],
    )
    with pytest.raises(ValueError, match="height, width, 3"):
        processor([image[..., 0]])
    save_checkpoint(tmp_path / "model.pt", config, tokenizer, model)
    assert (
        main(
            [
                "model",
                "export",
                str(tmp_path / "model.pt"),
                "--format",
                "hf",
                "--output",
                str(tmp_path / "hf"),
            ]
        )
        == 0
    )
    assert isinstance(AutoModel.from_pretrained(tmp_path / "hf"), PeroOcrModel)
    assert (
        main(
            [
                "model",
                "export",
                str(tmp_path / "model.pt"),
                "--format",
                "hf",
                "--output",
                str(tmp_path / "hf"),
            ]
        )
        == 2
    )


def test_export_without_the_extra_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = load_config(None, BACKBONE)
    tokenizer = CharTokenizer(Vocabulary("ab"), LayoutKind.CTC)
    save_checkpoint(tmp_path / "model.pt", config, tokenizer, build_model(config.model, tokenizer))
    monkeypatch.setitem(sys.modules, "pero_training.hf", None)  # import fails as without transformers
    assert (
        main(
            [
                "model",
                "export",
                str(tmp_path / "model.pt"),
                "--format",
                "hf",
                "--output",
                str(tmp_path / "hf"),
            ]
        )
        == 2
    )
    assert "pero-training[hf]" in capsys.readouterr().err and not (tmp_path / "hf").exists()
