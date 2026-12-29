"""The auxiliary CTC loss of encoder–decoders and the initialization of their encoder from a CTC model."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from lightning_fabric import Fabric

from pero_training.augment import model_input
from pero_training.cli import main
from pero_training.config import Config, ConfigError, dump_config, load_config
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.models import (
    CtcModel,
    EncoderDecoderModel,
    build_model,
    ctc_loss,
    greedy_decode,
    initialize_encoder,
    layout_kind,
    load_checkpoint,
    save_checkpoint,
)
from pero_training.models.checkpoint import CheckpointError, LoadedModel
from pero_training.models.pero import network_from_model
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary
from pero_training.training import SequenceObjective, Trainer, optimizer_step
from pero_training.training.step import build_objective

ENCODER = [
    "preprocessing.line_height=24",
    "model.backbone.blocks=[{channels: 16, convs: 1, pool: [2, 2]}, {channels: 32, convs: 1, pool: [2, 2]}]",
    "model.backbone.dropout=0",
    "model.encoder={type: transformer, dim: 48, heads: 4, layers: 1, ff: 96, dropout: 0}",
]
DECODER = ["model.type=encoder_decoder", "model.decoder={dim: 48, heads: 4, layers: 1, ff: 96, dropout: 0}"]
AUXILIARY = "model.auxiliary_ctc={weight: 0.5}"


def _config(*overrides: str) -> Config:
    return load_config(None, [*ENCODER, *overrides])


def _model(config: Config, symbols: str = "abc", seed: int = 0) -> tuple[Any, CharTokenizer]:
    tokenizer = CharTokenizer(Vocabulary(symbols), layout_kind(config.model))
    torch.manual_seed(seed)
    return build_model(config.model, tokenizer), tokenizer


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> LineDataset:
    path = tmp_path_factory.mktemp("auxiliary") / "data"
    writer = ShardedLmdbWriter(path, "png")
    write_units(
        rendered_units(12, height=24, split="train", name="tr")
        + rendered_units(3, height=24, seed=9, split="val", name="va"),
        writer,
    )
    writer.close({})
    return LineDataset(path)


def _batch(dataset: LineDataset, count: int = 8) -> Any:
    return model_input(LineCollator(24)([dataset[i] for i in range(count)]), "cpu")


def _symbols(dataset: LineDataset) -> str:
    texts = [dataset.metadata(i)["text"] for i in range(len(dataset))]
    return "".join(Vocabulary.build(texts).symbols)


def test_off_by_default_and_only_for_encoder_decoders() -> None:
    config = _config(*DECODER)
    assert config.model.auxiliary_ctc is None and "ctc_output" not in dict(_model(config)[0].named_children())
    objective = build_objective(config.model, CharTokenizer(Vocabulary("abc"), LayoutKind.AUTOREGRESSIVE))
    assert isinstance(objective, SequenceObjective) and objective.ctc_weight == 0.0
    weight = _config(*DECODER, "model.auxiliary_ctc={}").model.auxiliary_ctc
    assert weight is not None and weight.weight == 0.3
    with pytest.raises(ConfigError, match="only with type encoder_decoder"):
        _config(AUXILIARY)
    with pytest.raises(ConfigError, match="weight"):
        _config(*DECODER, "model.auxiliary_ctc={weight: 0}")


def test_head_leaves_the_rest_of_the_model_unchanged(dataset: LineDataset) -> None:
    symbols = _symbols(dataset)
    plain, tokenizer = _model(_config(*DECODER), symbols)
    config = _config(*DECODER, AUXILIARY)
    auxiliary, _ = _model(config, symbols)
    extra = {k for k in auxiliary.state_dict() if k not in plain.state_dict()}
    assert extra == {"ctc_output.weight", "ctc_output.bias"}
    assert all(torch.equal(v, auxiliary.state_dict()[k]) for k, v in plain.state_dict().items())
    batch = _batch(dataset)
    tokens = torch.zeros(8, 3, dtype=torch.int64)
    with torch.no_grad():
        old = plain.eval()(batch.images, batch.context_widths(), tokens)
        new = auxiliary.eval()(batch.images, batch.context_widths(), tokens)
    assert old.ctc is None and torch.equal(old.logits, new.logits)
    assert new.ctc.blank == len(tokenizer.vocabulary) and new.ctc.lengths.equal(new.memory_lengths)
    # The PERO engine network does not contain the head.
    with torch.no_grad():
        network = network_from_model(config, auxiliary)
    assert not any("ctc_output" in name for name in network.state_dict())


def test_objective_adds_the_weighted_ctc_loss(dataset: LineDataset) -> None:
    model, tokenizer = _model(_config(*DECODER, AUXILIARY), _symbols(dataset))
    model.eval()  # the same batch statistics in every pass
    batch = _batch(dataset)
    plain = SequenceObjective(tokenizer)(model, batch)
    combined = SequenceObjective(tokenizer, ctc_weight=0.5)(model, batch)
    ctc_tokenizer = CharTokenizer(tokenizer.vocabulary, LayoutKind.CTC)
    output = model(batch.images, batch.context_widths(), torch.zeros(8, 1, dtype=torch.int64))
    expected = ctc_loss(output.ctc, ctc_tokenizer.targets(batch.texts)).total
    assert plain.extra == {}
    assert torch.allclose(combined.total, plain.total + 0.5 * expected)
    assert torch.allclose(combined.extra["loss_ctc"], expected)
    assert torch.allclose(combined.extra["loss_decoder"], plain.total)
    # The CTC term trains the head and the encoder, not the decoder.
    (combined.total - SequenceObjective(tokenizer)(model, batch).total).backward()
    assert model.ctc_output.weight.grad.abs().sum() > 0
    assert model.encoder.core.projection.weight.grad.abs().sum() > 0
    assert model.decoder.output.weight.grad.abs().max() < 1e-5


def test_lines_without_a_ctc_path_keep_their_decoder_loss(dataset: LineDataset) -> None:
    model, tokenizer = _model(_config(*DECODER, AUXILIARY), _symbols(dataset))
    model.eval()
    record = dataset[0]
    narrow = dataclasses.replace(record, image=record.image[:, :9], text="aaaaaa", alignment=None)
    batch = model_input(LineCollator(24)([narrow, record]), "cpu")
    alone = model_input(LineCollator(24)([record]), "cpu")
    objective = SequenceObjective(tokenizer, ctc_weight=0.5)
    both, single = objective(model, batch), objective(model, alone)
    assert both.feasible == 2 and both.excluded == 0 and int(both.extra["ctc_infeasible"]) == 1
    assert torch.isfinite(both.total) and torch.allclose(both.extra["loss_ctc"], single.extra["loss_ctc"])
    assert both.extra["loss_decoder"] > single.extra["loss_decoder"]


def test_step_sums_the_parts_over_microbatches(dataset: LineDataset) -> None:
    model, tokenizer = _model(
        _config(*DECODER, AUXILIARY, "model.backbone.batch_norm=false"), _symbols(dataset)
    )
    fabric = Fabric(accelerator="cpu", devices=1)
    wrapped, optimizer = fabric.setup(model, torch.optim.SGD(model.parameters(), lr=0.0))
    objective = SequenceObjective(tokenizer, ctc_weight=0.5)
    whole = optimizer_step(fabric, wrapped, optimizer, objective, [_batch(dataset, 6)], 0.0)
    records = [dataset[i] for i in range(6)]
    parts = [model_input(LineCollator(24)(records[a:b]), "cpu") for a, b in ((0, 2), (2, 6))]
    split = optimizer_step(fabric, wrapped, optimizer, objective, parts, 0.0)
    assert split.loss == pytest.approx(whole.loss, rel=1e-4) and split.extra == pytest.approx(
        whole.extra, rel=1e-4
    )
    assert whole.loss * 6 == pytest.approx(
        whole.extra["loss_decoder"] + 0.5 * whole.extra["loss_ctc"], rel=1e-5
    )


def test_ctc_head_learns_to_read(dataset: LineDataset) -> None:
    model, tokenizer = _model(_config(*DECODER, AUXILIARY), _symbols(dataset))
    batch, objective = _batch(dataset), SequenceObjective(tokenizer, ctc_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(200):
        optimizer.zero_grad()
        output = objective(model.train(), batch)
        (output.total / output.feasible).backward()
        optimizer.step()
    with torch.no_grad():
        ctc = model.eval()(batch.images, batch.context_widths(), torch.zeros(8, 1, dtype=torch.int64)).ctc
    assert tuple(tokenizer.decode(line.ids) for line in greedy_decode(ctc)) == batch.texts


def test_encoder_initialization_from_a_ctc_model() -> None:
    source_config = _config("model.backbone.dropout=0.2")  # dropout may differ
    source, source_tokenizer = _model(source_config, seed=1)
    loaded = LoadedModel(source_config, source_tokenizer, source)
    config = _config(*DECODER, AUXILIARY)
    model, tokenizer = _model(config)
    decoder = {k: v.clone() for k, v in model.decoder.state_dict().items()}
    assert initialize_encoder(model, tokenizer, config, loaded) == ["backbone", "encoder", "ctc_output"]
    images, widths = torch.rand(2, 3, 24, 60), torch.tensor([60, 41])
    with torch.no_grad():
        expected = source.eval()(images, widths).logits
        actual = model.eval()(images, widths, torch.zeros(2, 1, dtype=torch.int64)).ctc.logits
    assert torch.equal(actual, expected)
    assert all(torch.equal(v, model.decoder.state_dict()[k]) for k, v in decoder.items())
    # Other characters: the head keeps its own initialization. Without a head only the encoder is copied.
    other, other_tokenizer = _model(config, "abd")
    assert initialize_encoder(other, other_tokenizer, config, loaded) == ["backbone", "encoder"]
    plain, _ = _model(_config(*DECODER))
    assert initialize_encoder(plain, tokenizer, _config(*DECODER), loaded) == ["backbone", "encoder"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("model.encoder.layers=2", "model.encoder.layers 2 vs 1"),
        ("model.encoder={type: multiscale_rnn, hidden: 8}", "model.encoder.type multiscale_rnn vs"),
        ("model.backbone.blocks=[{channels: 16, convs: 1, pool: [2, 2]}]", "model.backbone.blocks"),
        ("preprocessing.channel_order=rgb", "preprocessing.channel_order rgb vs bgr"),
    ],
)
def test_encoder_initialization_needs_the_same_architecture(override: str, message: str) -> None:
    source_config = _config(override)
    source, source_tokenizer = _model(source_config)
    config = _config(*DECODER)
    model, tokenizer = _model(config)
    with pytest.raises(CheckpointError, match=message):
        initialize_encoder(model, tokenizer, config, LoadedModel(source_config, source_tokenizer, source))
    with pytest.raises(CheckpointError, match="encoder_decoder into encoder_decoder"):
        initialize_encoder(model, tokenizer, config, LoadedModel(config, tokenizer, model))


def test_training_from_a_ctc_checkpoint(dataset: LineDataset, tmp_path: Path) -> None:
    vocabulary = tmp_path / "vocab.json"
    vocabulary.write_text(json.dumps(list(_symbols(dataset))), encoding="utf-8")
    config = _config(
        *DECODER,
        AUXILIARY,
        f"data.datasets=[{{name: a, path: {dataset.path}, validation_splits: [val]}}]",
        f"training.vocabulary={vocabulary}",
        "data.workers=0",
        "data.max_samples=4",
        "data.pool_size=8",
        "training.accelerator=cpu",
        "training.steps=2",
        "training.log_every=1",
        "training.optimizer.lr=0.000001",
        "evaluation.examples=0",
    )
    (tmp_path / "config.yaml").write_text(dump_config(config), encoding="utf-8")
    source_config = _config()
    source, tokenizer = _model(source_config, _symbols(dataset), seed=5)
    save_checkpoint(tmp_path / "ctc.pt", source_config, tokenizer, source)
    args = ["train", "-c", str(tmp_path / "config.yaml"), "--output", str(tmp_path / "run")]
    assert main([*args, "--init-encoder", str(tmp_path / "ctc.pt")]) == 0
    trained = load_checkpoint(tmp_path / "run/checkpoints/latest.pt").model
    assert isinstance(trained, EncoderDecoderModel) and isinstance(source, CtcModel)
    key = "core.projection.weight"
    assert torch.allclose(trained.encoder.state_dict()[key], source.encoder.state_dict()[key], atol=1e-4)
    session = json.loads((tmp_path / "run/run.json").read_text())["sessions"][0]
    assert session["init"] is None and session["init_encoder"].endswith("ctc.pt")
    log = [json.loads(line) for line in (tmp_path / "run/log.jsonl").read_text().splitlines()]
    train = [entry for entry in log if entry["group"] == "train"]
    assert train and all(
        entry["loss"] == pytest.approx(entry["loss_decoder"] + 0.5 * entry["loss_ctc"], rel=1e-4)
        for entry in train
    )
    # A resumed run keeps the initialized model; both options together are an error.
    fabric = Fabric(accelerator="cpu", devices=1)
    with pytest.raises(Exception, match="excludes --resume and --init"):
        Trainer(config, tmp_path / "x", fabric, init=tmp_path / "ctc.pt", init_encoder=tmp_path / "ctc.pt")
    assert main(["train", "--resume", str(tmp_path / "run"), "--init-encoder", str(tmp_path / "ctc.pt")]) == 2
