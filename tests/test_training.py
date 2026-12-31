"""Training orchestration: exact loss normalization across microbatches and ranks, skipped steps,
resume equivalence, DDP training/validation with uneven partitions, CLI and reporters."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
import shutil
import sys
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
from pero_training.evaluation import evaluate_recognizer
from pero_training.models import (
    CtcRecognizer,
    EncoderDecoderModel,
    build_ctc_model,
    build_model,
    load_checkpoint,
)
from pero_training.testing.datasets import rendered_units
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary
from pero_training.training import (
    CtcObjective,
    SequenceObjective,
    Trainer,
    TrainingError,
    finish_distributed,
    learning_rate,
    optimizer_step,
)
from pero_training.training.data import open_mixture, select_run_data, validation_limits
from pero_training.training.report import ClearMLReporter, LocalReporter

ALPHABET = "abcdeklmnorstx"
TINY = [
    "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 2]}, {channels: 16, convs: 1, pool: [2, 2]},"
    " {channels: 16, convs: 1, pool: [2, 1]}]",
    "model.encoder.hidden=16",
    "model.encoder.layers=1",
    "model.encoder.scales=2",
    "preprocessing.line_height=24",
]


def _write(path: Path, units: list[Any]) -> Path:
    writer = ShardedLmdbWriter(path, "png")
    write_units(units, writer)
    writer.close({})
    return path


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("training")
    for name, seed in (("a", 0), ("b", 1)):
        _write(
            root / name,
            rendered_units(24, height=24, seed=seed, split="train", name="tr")
            + rendered_units(3, height=24, seed=seed + 10, split="val", name="va"),
        )
    (root / "vocab.json").write_text(json.dumps(sorted(set(ALPHABET + " "))), encoding="utf-8")
    return root


def run_config(root: Path, *overrides: str) -> Config:
    datasets = (
        f"data.datasets=[{{name: a, path: {root / 'a'}, validation_splits: [val]}},"
        f" {{name: b, path: {root / 'b'}, weight: 0.5, validation_splits: [val]}}]"
    )
    return load_config(
        None,
        [
            *TINY,
            datasets,
            f"training.vocabulary={root / 'vocab.json'}",
            "data.max_samples=4",
            "data.pool_size=8",
            "data.workers=0",
            "training.accelerator=cpu",
            "training.steps=6",
            "training.log_every=2",
            "training.eval_every=3",
            "training.checkpoint_every=3",
            "training.schedule.warmup_steps=2",
            "evaluation.examples=2",
            *overrides,
        ],
    )


def test_learning_rate_schedules() -> None:
    assert learning_rate(0, 100, 1.0, "cosine", 10, 0.1) == pytest.approx(0.1)
    assert learning_rate(9, 100, 1.0, "cosine", 10, 0.1) == pytest.approx(1.0)
    assert learning_rate(10, 100, 1.0, "cosine", 10, 0.1) == pytest.approx(1.0)
    assert learning_rate(55, 100, 1.0, "cosine", 10, 0.1) == pytest.approx(0.55)
    assert learning_rate(100, 100, 1.0, "cosine", 10, 0.1) == pytest.approx(0.1)
    assert learning_rate(55, 100, 1.0, "linear", 10, 0.0) == pytest.approx(0.5)
    assert learning_rate(99, 100, 2.0, "constant", 0, 0.0) == 2.0


# Exact normalization -------------------------------------------------------------------------------------

TEXTS = ["ab", "abc", "b", "aab", "ca", "bbb", "a", "cab"]
INFEASIBLE = "abcabcabcabcabcabcabcabc"  # far more tokens than frames of a short line


def _lines(texts: list[str], width: int | None = None) -> Any:
    """A LineBatch (float images) of random lines whose pixels and width depend only on their text, so a
    line looks the same in any batch."""
    from pero_training.contracts import LineRecord

    records = []
    for number, text in enumerate(texts):
        generator = np.random.default_rng([ord(c) for c in text] or [0])
        columns = width or min(30 + 5 * len(text), 60)  # at most 15 frames
        image = generator.integers(0, 255, (24, columns, 3), dtype=np.uint8)
        records.append(LineRecord(f"l{number}-{text}", image, text))
    return model_input(LineCollator(24)(records), "cpu")


def _tokenizer() -> CharTokenizer:
    return CharTokenizer(Vocabulary("abc"), LayoutKind.CTC)


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    # No batch normalization and no dropout: the loss of a line must not depend on its batch.
    config = load_config(None, [*TINY, "model.backbone.batch_norm=false", "model.backbone.dropout=0"])
    return build_ctc_model(config.model, _tokenizer())


def _step(fabric: Any, splits: list[list[str]]) -> tuple[dict[str, torch.Tensor], Any]:
    """One SGD step (lr 1) over microbatches ``splits`` of this rank; returns the parameter update."""
    model = _model()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    model, optimizer = fabric.setup(model, optimizer)
    result = optimizer_step(
        fabric, model, optimizer, CtcObjective(_tokenizer()), [_lines(texts) for texts in splits], 1.0
    )
    after = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    return {k: after[k] - before[k] for k in before}, result


def _rank_step(fabric: Any, output: Path) -> dict[str, Any]:
    """One DDP step with uneven ranks. Rank 0: two microbatches, one of them entirely infeasible. Rank 1:
    one microbatch of five feasible lines and an infeasible one, then one with an empty target."""
    splits = [
        [[INFEASIBLE, INFEASIBLE], TEXTS[:3]],
        [[*TEXTS[3:], INFEASIBLE], [""]],
    ]
    update, result = _step(fabric, splits[fabric.global_rank])
    gathered = fabric.all_gather({k: v.contiguous() for k, v in update.items()})
    for values in gathered.values():  # every rank applied the same update
        assert torch.allclose(values[0], values[1], atol=1e-7)
    if fabric.is_global_zero:
        # Fabric joins the processes before it reads their return values, so large results must not go
        # through its queue (a full pipe blocks the process).
        torch.save(update, output)
    finish_distributed()  # no communication thread may outlive the rank (#55)
    return dataclasses.asdict(result)  # frozen dataclasses cannot be returned


def test_ddp_step_matches_single_process_reference(tmp_path: Path) -> None:
    fabric = Fabric(accelerator="cpu", devices=2, strategy="ddp_spawn")
    result = fabric.launch(_rank_step, tmp_path / "update.pt")
    update = torch.load(tmp_path / "update.pt", weights_only=True)
    assert (result["feasible"], result["excluded"]) == (9, 3) and result["updated"]
    # Reference: the mean loss over all lines of both ranks in one batch of one process.
    model = _model()
    output = CtcObjective(_tokenizer())(model, _lines([*TEXTS, "", INFEASIBLE, INFEASIBLE, INFEASIBLE]))
    assert (output.feasible, output.excluded) == (9, 3)
    (output.total / output.feasible).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None
        assert torch.allclose(-parameter.grad, update[name], atol=1e-6), name
    assert result["loss"] == pytest.approx(float(output.total.detach()) / output.feasible, rel=1e-5)


def test_step_without_feasible_lines_does_not_update() -> None:
    fabric = Fabric(accelerator="cpu", devices=1)
    model = _model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, weight_decay=0.5)
    model, optimizer = fabric.setup(model, optimizer)
    result = optimizer_step(
        fabric,
        model,
        optimizer,
        CtcObjective(_tokenizer()),
        [_lines([INFEASIBLE]), _lines([INFEASIBLE])],
        1.0,
    )
    assert not result.updated and result.skipped == "no_feasible_lines" and math.isnan(result.loss)
    assert (result.feasible, result.excluded) == (0, 2)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # no weight decay either
    assert not optimizer.state_dict()["state"]  # no AdamW moments
    assert all(p.grad is None for p in model.parameters())


class _NanObjective:
    """CTC objective whose loss (and so every gradient) is NaN."""

    def __init__(self) -> None:
        self.objective = CtcObjective(_tokenizer())

    def __call__(self, model: torch.nn.Module, batch: Any) -> Any:
        output = self.objective(model, batch)
        return dataclasses.replace(output, total=output.total * float("nan"))


@pytest.mark.parametrize("failure", ["no_feasible_lines", "non_finite_gradient"])
def test_skipped_step_restores_buffers_after_an_update(failure: str) -> None:
    torch.manual_seed(0)
    config = load_config(None, [*TINY, "model.backbone.dropout=0"])  # with batch normalization
    model = build_ctc_model(config.model, _tokenizer())
    fabric = Fabric(accelerator="cpu", devices=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.5)
    model, optimizer = fabric.setup(model, optimizer)
    objective = CtcObjective(_tokenizer())
    assert optimizer_step(fabric, model, optimizer, objective, [_lines(TEXTS)], 0.1).updated
    state = {k: v.clone() for k, v in model.state_dict().items()}
    moments = {k: v["exp_avg"].clone() for k, v in optimizer.state_dict()["state"].items()}
    if failure == "no_feasible_lines":
        result = optimizer_step(fabric, model, optimizer, objective, [_lines([INFEASIBLE, INFEASIBLE])], 0.1)
    else:
        result = optimizer_step(fabric, model, optimizer, _NanObjective(), [_lines(TEXTS[:4])], 0.1)
    assert not result.updated and result.skipped == failure
    after = model.state_dict()
    assert any("running_mean" in k for k in after)
    for key, value in state.items():  # parameters and BatchNorm buffers (statistics, batch counts)
        assert torch.equal(value, after[key]), key
    for key, saved in moments.items():
        assert torch.equal(saved, optimizer.state_dict()["state"][key]["exp_avg"])
        assert optimizer.state_dict()["state"][key]["step"] == 1


def test_zero_frame_batch_keeps_all_parameters_in_the_graph() -> None:
    model = _model()
    batch = _lines([""], width=1)  # one column: no valid frame, the recurrent layers do not run
    output = CtcObjective(_tokenizer())(model, batch)
    output.total.backward()
    assert output.feasible == 1  # an empty target needs no frame
    assert all(p.grad is not None for p in model.parameters())


SEQ_MODEL = (
    "model.type=encoder_decoder",
    "model.encoder={type: transformer, dim: 16, heads: 2, layers: 1, ff: 32, dropout: 0}",
    "model.decoder={dim: 16, heads: 2, layers: 1, ff: 32, dropout: 0}",
)


def test_sequence_objective_microbatches_equal_one_batch() -> None:
    # The step objective (mean per-line loss) does not depend on the split into microbatches.
    tokenizer = CharTokenizer(Vocabulary("abc"), LayoutKind.AUTOREGRESSIVE)
    config = load_config(
        None, [*TINY, *SEQ_MODEL, "model.backbone.batch_norm=false", "model.backbone.dropout=0"]
    )
    torch.manual_seed(0)
    reference = build_model(config.model, tokenizer)
    split = copy.deepcopy(reference)
    texts = ["ab", "c", "abcab", "", "bca"]
    objective = SequenceObjective(tokenizer)
    output = objective(reference.train(), _lines(texts))
    assert (output.feasible, output.excluded, output.tokens) == (5, 0, 11)
    (output.total / output.feasible).backward()
    fabric = Fabric(accelerator="cpu", devices=1)
    before = {k: v.detach().clone() for k, v in split.state_dict().items()}
    optimizer = torch.optim.SGD(split.parameters(), lr=1.0)
    model, optimizer = fabric.setup(split, optimizer)
    result = optimizer_step(fabric, model, optimizer, objective, [_lines(texts[:2]), _lines(texts[2:])], 1.0)
    assert result.updated and result.feasible == 5
    for name, parameter in reference.named_parameters():
        assert parameter.grad is not None
        update = split.state_dict()[name] - before[name]
        assert torch.allclose(-parameter.grad, update, atol=1e-6), name


def test_encoder_decoder_trains_with_the_shared_trainer(data_root: Path, tmp_path: Path) -> None:
    result = _fit(run_config(data_root, *SEQ_MODEL), tmp_path / "run")
    assert result["finished"] and result["validation"] is not None
    losses = [e["loss"] for e in _log(tmp_path / "run") if e["group"] == "train"]
    assert losses and all(math.isfinite(loss) for loss in losses)
    loaded = load_checkpoint(tmp_path / "run/checkpoints/latest.pt")
    assert isinstance(loaded.model, EncoderDecoderModel)
    assert loaded.tokenizer.layout.kind is LayoutKind.AUTOREGRESSIVE
    metrics = json.loads((tmp_path / "run/validation/step_00000006/metrics.json").read_text())
    assert metrics["evaluated"] == 6


# The trainer ----------------------------------------------------------------------------------------------


def _fit(config: Config, output: Path, **kwargs: Any) -> dict[str, Any]:
    fabric = Fabric(accelerator="cpu", devices=1)
    return Trainer(config, output, fabric, **kwargs).fit()


def test_interrupted_and_resumed_run_equals_an_uninterrupted_run(data_root: Path, tmp_path: Path) -> None:
    # Augmentation (record and device) and dropout are on: their seeds must be reproduced after resume.
    # The interruption (step 3) is after the warmup (2 steps), in the cosine decay; the budget and the
    # learning-rate schedule are the same in both runs.
    overrides = (
        "augmentation.preset=handwriting",
        "model.backbone.dropout=0.2",
        "training.accumulate=2",
        "training.checkpoint_every=4",
    )
    straight = _fit(run_config(data_root, *overrides), tmp_path / "straight")
    assert straight["finished"] and straight["state"]["step"] == 6 and straight["validation"] is not None
    fabric = Fabric(accelerator="cpu", devices=1)
    stopped = Trainer(run_config(data_root, *overrides), tmp_path / "resumed", fabric).fit(until=3)
    assert not stopped["finished"] and stopped["state"]["step"] == 3 and stopped["validation"] is not None
    with pytest.raises(TrainingError, match="already contains a run"):
        _fit(run_config(data_root, *overrides), tmp_path / "resumed")
    resumed = _fit(run_config(data_root, *overrides), tmp_path / "resumed", resume=True)
    assert resumed["state"] == straight["state"]
    first = torch.load(tmp_path / "straight/checkpoints/latest.pt", weights_only=True)
    second = torch.load(tmp_path / "resumed/checkpoints/latest.pt", weights_only=True)
    for key, value in first["model"].items():
        assert torch.equal(value, second["model"][key]), key
    for key, state in first["training"]["optimizer"]["state"].items():
        assert torch.equal(state["exp_avg"], second["training"]["optimizer"]["state"][key]["exp_avg"])
    straight_lr = [e["lr"] for e in _log(tmp_path / "straight") if e["group"] == "train"]
    resumed_lr = [e["lr"] for e in _log(tmp_path / "resumed") if e["group"] == "train"]
    assert resumed_lr == straight_lr and straight_lr[0] > straight_lr[-1]  # decaying, identically
    # Run files: config, sessions, log, validation results, best checkpoint.
    run = json.loads((tmp_path / "resumed/run.json").read_text())
    assert [s["start_step"] for s in run["sessions"]] == [0, 3] and run["sessions"][1]["resumed"]
    assert run["sessions"][0]["data"]["fingerprint"] == first["training"]["data_fingerprint"]
    log = _log(tmp_path / "straight")
    assert [e["step"] for e in log if e["group"] == "train"] == [2, 4, 6]
    assert [e["step"] for e in log if e["group"] == "validation"] == [3, 6]
    metrics = json.loads((tmp_path / "straight/validation/step_00000006/metrics.json").read_text())
    assert metrics["evaluated"] == 6 and set(metrics["metrics"]["diplomatic"]["sources"]) == {
        "a/rendered",
        "b/rendered",
    }
    best = load_checkpoint(tmp_path / "straight/checkpoints/best.pt")
    assert best.training is not None and best.training["state"]["best_step"] in (3, 6)


def _log(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(
    ("override", "key"),
    [
        ("training.optimizer.lr=0.01", "training.optimizer.lr"),
        ("training.schedule.warmup_steps=5", "training.schedule.warmup_steps"),
        ("training.accumulate=2", "training.accumulate"),
        ("run.seed=3", "run.seed"),
        ("data.max_samples=3", "data.max_samples"),
        ("data.validation_lines=2", "data.validation_lines"),
        ("model.encoder.hidden=32", "model.encoder.hidden"),
        ("augmentation.preset=printed", "augmentation.preset"),
    ],
)
def test_resume_rejects_stream_objective_and_optimizer_changes(
    data_root: Path, tmp_path: Path, override: str, key: str
) -> None:
    _fit(run_config(data_root, "training.steps=2"), tmp_path / "run")
    with pytest.raises(TrainingError, match=re.escape(key)):
        _fit(run_config(data_root, "training.steps=4", override), tmp_path / "run", resume=True)


def test_resume_allows_budget_reporting_and_location_changes(data_root: Path, tmp_path: Path) -> None:
    _fit(run_config(data_root, "training.steps=2"), tmp_path / "run")
    moved = tmp_path / "moved_a"
    shutil.copytree(data_root / "a", moved)
    config = run_config(data_root, "training.steps=4", "training.log_every=1", "data.workers=1").model_dump()
    config["data"]["datasets"][0]["path"] = str(moved)  # same contents elsewhere
    result = _fit(Config.model_validate(config), tmp_path / "run", resume=True)
    assert result["state"]["step"] == 4
    # Weights and splits per dataset are part of the stream.
    reweighted = run_config(data_root, "training.steps=6").model_dump()
    reweighted["data"]["datasets"][1]["weight"] = 2.0
    with pytest.raises(TrainingError, match=re.escape("data.datasets.b.weight")):
        _fit(Config.model_validate(reweighted), tmp_path / "run", resume=True)
    renamed = run_config(data_root, "training.steps=6").model_dump()
    renamed["data"]["datasets"][1]["name"] = "c"
    with pytest.raises(TrainingError, match=re.escape("data.datasets")):
        _fit(Config.model_validate(renamed), tmp_path / "run", resume=True)
    # A dataset rebuilt with other contents at the configured location is refused by its fingerprint.
    rebuilt = tmp_path / "rebuilt_b"
    _write(
        rebuilt,
        rendered_units(24, height=24, seed=5, split="train", name="tr")
        + rendered_units(3, height=24, seed=11, split="val", name="va"),
    )
    changed = run_config(data_root, "training.steps=6").model_dump()
    changed["data"]["datasets"][1]["path"] = str(rebuilt)
    with pytest.raises(TrainingError, match="training data changed"):
        _fit(Config.model_validate(changed), tmp_path / "run", resume=True)
    with pytest.raises(TrainingError, match="cannot resume"):
        _fit(run_config(data_root), tmp_path / "missing", resume=True)


def test_warm_start_takes_model_and_tokenizer_from_the_checkpoint(data_root: Path, tmp_path: Path) -> None:
    _fit(run_config(data_root, "training.steps=2"), tmp_path / "base")
    # The new config asks for another model and vocabulary: the checkpoint's are used.
    config = run_config(data_root, "training.steps=2", "model.encoder.hidden=32", "training.vocabulary=null")
    result = _fit(config, tmp_path / "tuned", init=tmp_path / "base/checkpoints/latest.pt")
    assert result["state"]["step"] == 2
    tuned = load_checkpoint(tmp_path / "tuned/checkpoints/latest.pt")
    assert tuned.config.model.encoder.hidden == 16
    assert json.loads((tmp_path / "tuned/run.json").read_text())["sessions"][0]["init"].endswith("latest.pt")


def test_training_stops_after_too_many_skipped_steps(data_root: Path, tmp_path: Path) -> None:
    # A horizontal stride of 64 leaves far fewer frames than characters: no line is feasible.
    config = run_config(
        data_root,
        "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 8]},"
        " {channels: 8, convs: 1, pool: [2, 8]}]",
        "training.max_skipped_steps=3",
    )
    with pytest.raises(TrainingError, match="3 consecutive steps without an update"):
        _fit(config, tmp_path / "run")
    state = load_checkpoint(tmp_path / "run/checkpoints/latest.pt").training
    assert state is not None and state["state"]["step"] == 0 and state["state"]["attempts"] == 3
    assert state["state"]["batches"] == 3
    log = (tmp_path / "run/log.jsonl").read_text() if (tmp_path / "run/log.jsonl").exists() else ""
    assert '"group": "train"' not in log  # nothing was trained, nothing to report
    with pytest.raises(ValueError, match="fits the batch limits"):  # every line has several tokens
        _fit(run_config(data_root, "data.max_target_length=1"), tmp_path / "none")


def _ddp_fit(fabric: Fabric, config: Config, output: Path) -> dict[str, Any]:
    result = Trainer(config, output, fabric).fit()
    finish_distributed()  # no communication thread may outlive the rank (#55)
    return result


def test_ddp_training_with_an_empty_validation_partition(data_root: Path, tmp_path: Path) -> None:
    # One validation line for two ranks: rank 1 evaluates nothing, and results are gathered once.
    config = run_config(data_root, "data.validation_lines=1", "training.steps=4", "training.eval_every=2")
    fabric = Fabric(accelerator="cpu", devices=2, strategy="ddp_spawn")
    result = fabric.launch(_ddp_fit, config, tmp_path / "ddp")
    assert result["state"]["step"] == 4 and result["state"]["world_size"] == 2
    metrics = json.loads((tmp_path / "ddp/validation/step_00000004/metrics.json").read_text())
    assert metrics["evaluated"] == 1 and len(metrics["timing"]["ranks"]) == 2
    log = [json.loads(line) for line in (tmp_path / "ddp/log.jsonl").read_text().splitlines()]
    assert all(e["lines_per_s"] > 0 for e in log if e["group"] == "train")


def test_ddp_validation_uses_the_saved_model(data_root: Path, tmp_path: Path) -> None:
    # BatchNorm is on, so the ranks' running statistics diverge in training; validation (both ranks
    # evaluate lines) must evaluate exactly the model of the saved checkpoint.
    config = run_config(data_root, "training.steps=3", "training.eval_every=3", "training.log_every=3")
    fabric = Fabric(accelerator="cpu", devices=2, strategy="ddp_spawn")
    fabric.launch(_ddp_fit, config, tmp_path / "ddp")
    metrics = json.loads((tmp_path / "ddp/validation/step_00000003/metrics.json").read_text())
    assert [r["lines"] for r in metrics["timing"]["ranks"]] == [3, 3]
    lines = [
        json.loads(x)
        for x in (tmp_path / "ddp/validation/step_00000003/lines.jsonl").read_text().splitlines()
    ]
    loaded = load_checkpoint(tmp_path / "ddp/checkpoints/latest.pt")
    data = select_run_data(loaded.config, open_mixture(loaded.config))
    evaluation = evaluate_recognizer(
        data.mixture,
        CtcRecognizer(loaded.model, loaded.tokenizer),
        data.validation,
        validation_limits(loaded.config),
        channel_order=loaded.config.preprocessing.channel_order,
    )
    independent = {line.line_id: line for line in evaluation.lines}
    assert sorted(independent) == sorted(line["line_id"] for line in lines)
    for line in lines:
        assert line["prediction"] == independent[line["line_id"]].prediction
        assert line["confidence"] == pytest.approx(independent[line["line_id"]].confidence, abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_bf16_training_smoke(data_root: Path, tmp_path: Path) -> None:
    config = run_config(data_root, "training.accelerator=cuda", "training.precision=bf16-mixed")
    fabric = Fabric(accelerator="cuda", devices=1, precision="bf16-mixed")
    result = Trainer(config, tmp_path / "gpu", fabric).fit()
    assert result["state"]["step"] == 6 and result["state"]["skipped"] == 0
    log = [json.loads(line) for line in (tmp_path / "gpu/log.jsonl").read_text().splitlines()]
    train = [e for e in log if e["group"] == "train"]
    assert all(
        math.isfinite(e["loss"]) and e["peak_reserved_gb"] >= e["peak_allocated_gb"] > 0 for e in train
    )
    # Interrupt and resume on the GPU: the optimizer state must follow the parameters to the device.
    stopped = Trainer(config, tmp_path / "gpu_resume", fabric).fit(until=3)
    assert not stopped["finished"]
    resumed = Trainer(config, tmp_path / "gpu_resume", fabric, resume=True).fit()
    assert resumed["finished"] and resumed["state"]["step"] == 6 and resumed["state"]["skipped"] == 0


# CLI and reporters -----------------------------------------------------------------------------------------


def test_cli_train_resume_and_vocabulary(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vocabulary = tmp_path / "vocab.json"
    assert (
        main(["data", "vocabulary", str(data_root / "a"), str(data_root / "b"), "--output", str(vocabulary)])
        == 0
    )
    texts = [LineDataset(data_root / n).metadata(i)["text"] for n in "ab" for i in range(27)]
    assert json.loads(vocabulary.read_text()) == Vocabulary.build(texts).to_json()  # streamed, same result
    config = run_config(data_root, f"training.vocabulary={vocabulary}", "training.steps=2")
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")  # JSON is YAML
    capsys.readouterr()
    assert main(["train", "-c", str(path), "--output", str(tmp_path / "run")]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["state"]["step"] == 2
    assert main(["train", "--resume", str(tmp_path / "run"), "-o", "training.steps=3"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["state"]["step"] == 3
    assert main(["train", "-c", str(path), "--output", str(tmp_path / "run")]) == 2
    assert "already contains a run" in capsys.readouterr().err
    assert main(["train", "--resume", str(tmp_path / "run"), "-c", str(path)]) == 2
    assert main(["train", "-c", str(path)]) == 2  # no output directory


def test_local_reporter_and_missing_clearml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    stream = io.StringIO()
    reporter = LocalReporter(tmp_path, stream)
    reporter.scalars(10, "train", {"loss": 0.5, "lr": 1e-4, "lines_per_s": 100.0, "tokens_per_s": 5.0})
    reporter.close()
    assert stream.getvalue() == "[train] step 10 loss 0.5 lr 0.0001 lines_per_s 100\n"
    assert json.loads((tmp_path / "log.jsonl").read_text()) == {
        "step": 10,
        "group": "train",
        "loss": 0.5,
        "lr": 1e-4,
        "lines_per_s": 100.0,
        "tokens_per_s": 5.0,
    }
    monkeypatch.setitem(sys.modules, "clearml", None)  # not installed
    with pytest.raises(RuntimeError, match="pip install"):
        ClearMLReporter(load_config().training.clearml, "task", {})


@pytest.mark.parametrize("fused", [False, True])
def test_resumed_optimizer_state_takes_the_layout_of_its_parameters(fused: bool) -> None:
    """A CUDA run stores channels-last moments of its convolutions; a resumed run with NCHW weights must
    apply them to the right weights, also with the fused kernel, which ignores strides."""
    from pero_training.training.trainer import adapt_optimizer_state

    torch.manual_seed(0)
    stored = torch.nn.Conv2d(3, 4, 3)
    resumed = copy.deepcopy(stored)
    stored.to(memory_format=torch.channels_last)
    gradients = [[torch.randn_like(p) for p in resumed.parameters()] for _ in range(2)]

    def step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, number: int) -> None:
        for parameter, gradient in zip(model.parameters(), gradients[number], strict=True):
            parameter.grad = torch.empty_like(parameter).copy_(gradient)  # in the parameter's layout
        optimizer.step()

    source = torch.optim.AdamW(stored.parameters(), lr=0.1, fused=True)  # as a CUDA run stores it
    step(stored, source, 0)
    target = torch.optim.AdamW(resumed.parameters(), lr=0.1, fused=fused)
    step(resumed, target, 0)  # the same first update, in NCHW
    target.load_state_dict(copy.deepcopy(source.state_dict()))  # as from a file: no shared tensors
    adapt_optimizer_state(target, fused)
    for parameter in resumed.parameters():
        state = target.state[parameter]
        assert state["exp_avg"].stride() == parameter.stride()
        assert state["exp_avg_sq"].stride() == parameter.stride()
    assert all(group["fused"] == fused for group in target.param_groups)
    step(stored, source, 1)
    step(resumed, target, 1)
    for a, b in zip(stored.parameters(), resumed.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)
