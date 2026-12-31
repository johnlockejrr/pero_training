"""Training and evaluation on multi-line windows (#44): the mixed batch stream, the line separator in the
vocabulary, window metrics, the trainer with windows (also resumed), ``evaluate windows`` and windowed
inference (``evaluate model --preset windowed``)."""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from lightning_fabric import Fabric

from pero_training.cli import main
from pero_training.config import Config, load_config
from pero_training.data.batching import BatchLimits, DynamicBatchSampler
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.mixed import LINES, WINDOWS, BatchKinds, MixedBatchSampler
from pero_training.data.records import encode_image, record_metadata
from pero_training.evaluation.evaluator import Prediction
from pero_training.evaluation.metrics import EditCounts
from pero_training.evaluation.windows import score_window, summarize_windows
from pero_training.inference.windowed import (
    WindowedReader,
    WindowedSettings,
    chunk_starts,
    merge_overlap,
    page_groups,
    plan_windows,
    prepare_page,
    resized_line,
)
from pero_training.models import load_checkpoint
from pero_training.testing.synthetic import DEFAULT_WORDS, synthetic_lines
from pero_training.text.normalization import NormalizationPolicy
from pero_training.training import Trainer
from pero_training.training.data import (
    check_window_tokenizer,
    new_tokenizer,
    open_mixture,
    select_run_data,
    windows_per_batch,
)

# The mixed batch stream -------------------------------------------------------------------------------


def test_batch_kinds_are_deterministic_and_counted_without_iteration() -> None:
    kinds = BatchKinds(0.3, seed=5, rank=1)
    flags = [kinds.is_window(n) for n in range(10_000)]
    assert 0.27 < np.mean(flags) < 0.33
    for n in (0, 1, 4095, 4096, 9999):
        assert kinds.windows_before(n) == sum(flags[:n])
    assert flags == [BatchKinds(0.3, seed=5, rank=1).is_window(n) for n in range(10_000)]
    assert flags != [BatchKinds(0.3, seed=5, rank=0).is_window(n) for n in range(10_000)]
    assert BatchKinds(0.0, 0).windows_before(100) == 0 and BatchKinds(1.0, 0).windows_before(100) == 100


class _Index:
    def __init__(self, count: int) -> None:
        rng = np.random.default_rng(0)
        self.columns = {
            "width": rng.integers(50, 400, count),
            "height": np.full(count, 40),
            "nfc_length": rng.integers(1, 30, count),
            "text_length": rng.integers(1, 30, count),
        }

    def __getitem__(self, column: str) -> np.ndarray:
        return self.columns[column]

    def __len__(self) -> int:
        return len(self.columns["width"])


def _mixed(start: int, rank: int = 0, world_size: int = 2, fraction: float = 0.4) -> MixedBatchSampler:
    index = _Index(500)
    lines = DynamicBatchSampler(
        index,  # type: ignore[arg-type]
        itertools.cycle(range(500)),
        BatchLimits(line_height=40, max_samples=8),
        pool_size=64,
        seed=3,
        rank=rank,
    )
    return MixedBatchSampler(
        lines, BatchKinds(fraction, 3, rank), 4, rank=rank, world_size=world_size, start=start
    )


def test_mixed_stream_resumes_exactly_and_ranks_get_disjoint_windows() -> None:
    full = list(itertools.islice(iter(_mixed(0)), 60))
    assert [batch[0][0] for batch in full] == list(range(60))
    kinds = {batch[0][1] for batch in full}
    assert kinds == {LINES, WINDOWS}
    for start in (1, 17, 41):
        resumed = list(itertools.islice(iter(_mixed(start)), 60 - start))
        assert resumed == full[start:]
    windows = [key[2] for rank in (0, 1) for b in itertools.islice(iter(_mixed(0, rank)), 60) for key in b]
    window_ids = [
        key[2]
        for rank in (0, 1)
        for b in itertools.islice(iter(_mixed(0, rank)), 60)
        for key in b
        if key[1] == WINDOWS
    ]
    assert len(window_ids) == len(set(window_ids)) and windows
    only_windows = list(itertools.islice(iter(_mixed(0, fraction=1.0)), 3))
    assert [[key[2] for key in batch] for batch in only_windows] == [
        [0, 1, 2, 3],
        [8, 9, 10, 11],
        [16, 17, 18, 19],
    ]


# Window metrics -------------------------------------------------------------------------------------


def test_window_scores() -> None:
    nfc = NormalizationPolicy.NFC
    exact = score_window(0, "w0", "ab cd\nef", "ab  cd\nef ", nfc, "\n")
    assert exact.characters.errors == 0 and exact.lines == EditCounts(0, 0, 0, 7)
    missing = score_window(1, "w1", "ab cd\nef", "ab cd ef", nfc, "\n")
    assert missing.characters.errors == 1 and missing.flat.errors == 0 and missing.lines is None
    extra = score_window(2, "w2", "abc", "ab\nc", nfc, "\n")
    assert extra.predicted_lines == 2 and extra.characters.errors == 1
    summary = summarize_windows([exact, missing, extra])
    assert summary["windows"] == 3 and summary["lines"] == 5
    assert summary["line_count_accuracy"] == pytest.approx(1 / 3)
    assert summary["missing_breaks"] == 1 and summary["extra_breaks"] == 1
    assert summary["cer"] == pytest.approx(2 / (8 + 8 + 3)) and summary[
        "cer_without_breaks"
    ] == pytest.approx(1 / 19)
    assert summary["line_cer"] == 0 and summary["line_cer_windows"] == 1 and summary["exact_windows"] == 1


# Training with windows -----------------------------------------------------------------------------

TINY = (
    "model.type=encoder_decoder",
    "model.backbone.blocks=[{channels: 8, convs: 1, pool: [2, 2]}, {channels: 16, convs: 1, pool: [2, 2]},"
    " {channels: 16, convs: 1, pool: [2, 2]}]",
    "model.encoder={type: transformer, dim: 32, heads: 2, layers: 1, ff: 64}",
    "model.decoder={dim: 32, heads: 2, layers: 1, ff: 64, max_length: 160}",
    "preprocessing.line_height=24",
)


def _pages(count: int, lines: int, split: str, seed: int) -> list[Any]:
    units = []
    for number in range(count):
        records = synthetic_lines(
            lines, seed=seed + number, min_words=2, max_words=4, lines_per_document=lines
        )
        records = [
            dataclasses.replace(r, page_id=f"{split}{number}", split=split, source="synthetic")
            for r in records
        ]
        units.append(
            (f"{split}{number}", [(record_metadata(r), encode_image(r.image, "png")) for r in records], {})
        )
    return units


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("windows")
    writer = ShardedLmdbWriter(root / "pages", "png")
    write_units(_pages(4, 6, "train", 0) + _pages(2, 6, "val", 100), writer)
    writer.close({})
    symbols = sorted(set("".join(DEFAULT_WORDS)) | {" "})
    (root / "vocab.json").write_text(json.dumps(symbols), encoding="utf-8")
    return root


def _config(root: Path, *overrides: str) -> Config:
    return load_config(
        None,
        [
            *TINY,
            f"data.datasets=[{{name: pages, path: {root / 'pages'}, validation_splits: [val]}}]",
            f"training.vocabulary={root / 'vocab.json'}",
            "data.max_samples=4",
            "data.pool_size=8",
            "data.workers=0",
            "data.windows={fraction: 0.5, width: 480, gap: 12, max_samples: 2, validation_windows: 3}",
            "training.accelerator=cpu",
            "training.steps=6",
            "training.log_every=2",
            "training.eval_every=3",
            "training.checkpoint_every=3",
            "training.schedule.warmup_steps=2",
            "evaluation.examples=0",
            *overrides,
        ],
    )


def test_windows_need_the_line_separator(data_root: Path) -> None:
    config = _config(data_root)
    tokenizer = new_tokenizer(config)
    assert tokenizer.vocabulary.symbols[-1] == "\n"
    check_window_tokenizer(config, tokenizer)
    lines_only = new_tokenizer(
        _config(data_root, "data.windows.fraction=0", "data.windows.validation_windows=0")
    )
    assert "\n" not in lines_only.vocabulary
    with pytest.raises(ValueError, match="line separator"):
        check_window_tokenizer(config, lines_only)
    assert windows_per_batch(config) == 2
    pixels = _config(data_root, "data.windows.max_samples=null", "data.max_pixels=30000")
    assert windows_per_batch(pixels) == 2  # 30000 // (24 * 480)
    data = select_run_data(config, open_mixture(config))
    assert len(data.window_train) == 24 and len(data.window_validation) == 12


def _fit(config: Config, output: Path, **kwargs: Any) -> dict[str, Any]:
    return Trainer(config, output, Fabric(accelerator="cpu", devices=1), **kwargs).fit()


def test_training_with_windows_validates_and_resumes_exactly(data_root: Path, tmp_path: Path) -> None:
    overrides = ("augmentation.preset=printed", "training.checkpoint_every=4")
    straight = _fit(_config(data_root, *overrides), tmp_path / "straight")
    assert straight["finished"]
    log = [json.loads(line) for line in (tmp_path / "straight/log.jsonl").read_text().splitlines()]
    windows = [entry for entry in log if entry["group"] == "validation_windows"]
    assert [entry["step"] for entry in windows] == [3, 6] and "cer" in windows[0]
    records = (tmp_path / "straight/validation/step_00000006/windows.jsonl").read_text().splitlines()
    assert len(records) == 3 and all("\n" in json.loads(r)["reference"] for r in records)
    metrics = json.loads((tmp_path / "straight/validation/step_00000006/metrics.json").read_text())
    assert metrics["windows"]["windows"] == 3
    # Interrupted at step 3 and resumed: the same model, also with window batches in the stream.
    Trainer(_config(data_root, *overrides), tmp_path / "resumed", Fabric(accelerator="cpu", devices=1)).fit(
        until=3
    )
    resumed = _fit(_config(data_root, *overrides), tmp_path / "resumed", resume=True)
    assert resumed["state"] == straight["state"]
    first = torch.load(tmp_path / "straight/checkpoints/latest.pt", weights_only=True)
    second = torch.load(tmp_path / "resumed/checkpoints/latest.pt", weights_only=True)
    for key, value in first["model"].items():
        assert torch.equal(value, second["model"][key]), key


def test_warm_start_without_the_separator_is_refused(data_root: Path, tmp_path: Path) -> None:
    lines = ("data.windows.fraction=0", "data.windows.validation_windows=0", "training.steps=1")
    _fit(_config(data_root, *lines), tmp_path / "lines")
    with pytest.raises(ValueError, match="line separator"):
        _fit(
            _config(data_root, "training.steps=1"),
            tmp_path / "windows",
            init=tmp_path / "lines/checkpoints/latest.pt",
        )


def test_evaluate_windows_command(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fit(_config(data_root, "training.steps=2", "data.windows.validation_windows=0"), tmp_path / "run")
    checkpoint = tmp_path / "run/checkpoints/latest.pt"
    assert "\n" in load_checkpoint(checkpoint).tokenizer.vocabulary
    code = main(
        [
            "evaluate", "windows", str(checkpoint), str(data_root / "pages"), "--split", "val",
            "--windows", "5", "--batch-size", "2", "--device", "cpu", "--output", str(tmp_path / "eval"),
        ]
    )  # fmt: skip
    assert code == 0
    metrics = json.loads((tmp_path / "eval/metrics.json").read_text())
    assert metrics["metrics"]["windows"] == 5 and metrics["settings"]["width"] == 480
    assert metrics["separator_in_vocabulary"] and metrics["min_confidence"] == 0.5
    assert metrics["alignments"] is None and metrics["unterminated_windows"] is not None
    assert metrics["max_output_tokens"] == load_checkpoint(checkpoint).config.model.decoder.max_length
    assert len((tmp_path / "eval/windows.jsonl").read_text().splitlines()) == 5
    assert '"windows": 5' in capsys.readouterr().out
    # Windows come only from aligned lines; a dataset without any is an error.
    assert LineDataset(data_root / "pages").index["alignment"].min() > 0


# Windowed inference -----------------------------------------------------------------------------------


def test_window_plans_pack_lines_and_chunk_long_ones() -> None:
    settings = WindowedSettings(width=100, gap=10, overlap=20)
    plans = plan_windows([40, 40, 30, 250, 20], settings)
    assert [[(p.line, p.start, p.end, p.x) for p in plan.pieces] for plan in plans] == [
        [(0, 0, 40, 0), (1, 0, 40, 50)],
        [(2, 0, 30, 0)],
        [(3, 0, 100, 0)],
        [(3, 80, 180, 0)],
        [(3, 150, 250, 0)],
        [(4, 0, 20, 0)],
    ]
    assert [plan.chunk for plan in plans] == [False, False, True, True, True, False]
    assert len(plan_windows([10] * 5, dataclasses.replace(settings, max_lines=2))) == 3
    assert chunk_starts(100, 100, 20) == [0] and chunk_starts(101, 100, 20) == [0, 1]
    with pytest.raises(ValueError, match="overlap"):
        WindowedSettings(width=100, overlap=100)


@pytest.mark.parametrize(
    "line",
    [
        "Kapitola prvni " + "." * 60 + " 17",  # dot leader
        "0,00 " * 8 + "0,00",  # a row of a table
        "the quick brown fox jumps over the lazy dog",
    ],
)
@pytest.mark.parametrize("overlap", [4, 8, 13])
def test_overlapping_chunk_texts_are_joined_once(line: str, overlap: int) -> None:
    cut = len(line) // 2
    left, right = line[: cut + overlap // 2], line[cut - (overlap - overlap // 2) :]
    assert merge_overlap(left, right, overlap) == line
    # An estimate of the overlap off by one still joins text that does not repeat.
    if "fox" in line:
        assert merge_overlap(left, right, overlap + 1) == line


def test_overlap_merge_edge_cases() -> None:
    assert merge_overlap("the quick brxwn fox", "brown fox jumps", 9) == "the quick brxwn fox jumps"
    assert merge_overlap("abc", "xyz123", 3) == "abc123"  # no agreement: drop the expected overlap
    assert merge_overlap("the cat", " tall man", 0) == "the cat tall man"  # no overlap: concatenate


class _Reader:
    """A recognizer that reads the texts of the shown pieces from the records (in proportion to the columns
    of chunks) and, for windows of more lines than ``merge_above``, loses one line break."""

    def __init__(self, records: list[Any], merge_above: int = 99) -> None:
        self.texts = {record.line_id: record.text for record in records}
        self.merge_above, self.calls = merge_above, 0

    def __call__(self, batch: Any) -> list[Prediction]:
        self.calls += 1
        predictions = []
        for placement in batch.placements:
            parts = []
            for piece in placement.slices:
                text = self.texts[piece.line_id]
                first = round(piece.crop_start / piece.line_width * len(text))
                parts.append(text[first : round(piece.crop_end / piece.line_width * len(text))])
            if len(parts) > self.merge_above:
                parts = [parts[0] + " " + parts[1], *parts[2:]]
            predictions.append(Prediction("\n".join(parts), 0.9))
        return predictions


def test_windowed_reader_reconstructs_lines(data_root: Path) -> None:
    dataset = LineDataset(data_root / "pages")
    groups = page_groups(dataset, np.arange(len(dataset)))
    assert len(groups) == 6 and all(len(group) == 6 for group in groups)
    records = [dataset[sample] for sample in groups[0]]
    assert [record.reading_order for record in records] == sorted(r.reading_order for r in records)
    widths = [resized_line(record, 24).shape[1] for record in records]
    # A window narrower than the widest line: it is read in chunks, the others are packed.
    settings = WindowedSettings(width=max(widths) - 20, gap=12, line_height=24, overlap=60, batch_size=3)
    reader = WindowedReader(_Reader(records), settings)
    predictions = reader.read_page(records)
    assert [p.text for p in predictions] == [record.text for record in records]
    assert reader.stats.long_lines >= 1 and reader.stats.packed_windows >= 1
    assert reader.stats.mismatched_windows == 0 and all(p.confidence == 0.9 for p in predictions)
    assert set(reader.pieces) == {record.line_id for record in records}
    # The windows of several pages share batches; the pages come out in order.
    pages = [[dataset[sample] for sample in group] for group in groups]
    prepared = [prepare_page(page, settings) for page in pages]
    count = sum(len(page.windows) for page in prepared)
    recognizer = _Reader([record for page in pages for record in page])
    reader = WindowedReader(recognizer, dataclasses.replace(settings, batch_size=count // 2 + 1))
    read = list(reader.read_pages(prepared))
    assert recognizer.calls == 2 and all(a is b for (a, _), b in zip(read, prepared, strict=True))
    assert [[p.text for p in predictions] for _, predictions in read] == [[r.text for r in p] for p in pages]
    # A window whose prediction misses a line break: its lines are read again alone, or kept in order.
    wide = dataclasses.replace(settings, width=sum(widths) + 12 * 6)
    reader = WindowedReader(_Reader(records, merge_above=1), wide)
    assert [p.text for p in reader.read_page(records)] == [record.text for record in records]
    assert reader.stats.mismatched_windows == 1 and reader.stats.reread_lines == 6
    assert all(len(shown) == 2 for shown in reader.pieces.values())  # the window and the re-read
    reader = WindowedReader(_Reader(records, merge_above=1), dataclasses.replace(wide, on_mismatch="keep"))
    kept = [p.text for p in reader.read_page(records)]
    assert kept[0] == records[0].text + " " + records[1].text and kept[-1] == ""


def test_evaluate_model_windowed_preset(data_root: Path, tmp_path: Path) -> None:
    _fit(_config(data_root, "training.steps=2", "data.windows.validation_windows=0"), tmp_path / "run")
    code = main(
        [
            "evaluate", "model", str(tmp_path / "run/checkpoints/latest.pt"), str(data_root / "pages"),
            "--split", "val", "--preset", "windowed", "--device", "cpu", "--window-batch-size", "2",
            "--output", str(tmp_path / "eval"),
        ]
    )  # fmt: skip
    assert code == 0
    metrics = json.loads((tmp_path / "eval/metrics.json").read_text())
    windows = metrics["inference"]["windows"]
    assert metrics["inference"]["preset"] == "windowed" and windows["width"] == 480 and windows["gap"] == 12
    assert windows["windows"] >= windows["packed_windows"] > 0 and metrics["timing"]["pages"] == 2
    assert len((tmp_path / "eval/lines.jsonl").read_text().splitlines()) == 12
    # A model trained without windows cannot split its prediction into lines.
    lines = ("data.windows.fraction=0", "data.windows.validation_windows=0", "training.steps=1")
    _fit(_config(data_root, *lines), tmp_path / "lines")
    code = main(
        [
            "evaluate", "model", str(tmp_path / "lines/checkpoints/latest.pt"), str(data_root / "pages"),
            "--preset", "windowed", "--device", "cpu", "--output", str(tmp_path / "eval-lines"),
        ]
    )  # fmt: skip
    assert code == 2
    for options in (
        ["--window-overlap", "100"],
        ["--max-pixels", "100000", "--preset", "windowed"],
        ["--max-lines", "8", "--preset", "windowed"],
    ):
        code = main(
            [
                "evaluate", "model", str(tmp_path / "run/checkpoints/latest.pt"), str(data_root / "pages"),
                "--device", "cpu", "--output", str(tmp_path / "eval-options"), *options,
            ]
        )  # fmt: skip
        assert code == 2
