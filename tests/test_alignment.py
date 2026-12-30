"""Offline CTC alignment (#19): forced alignment, text units and offsets, spans in crop coordinates,
quality checks, alignment sets next to LMDB datasets (resume, overlay), the CLI, and (with
``PERO_OCR_PYTHON``) equality with PERO OCR's own forced alignment."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pero_training.alignment.ctc import AlignmentSettings, CtcAligner, FailureReason, text_units
from pero_training.alignment.frames import EngineFrames, ModelFrames
from pero_training.alignment.run import align_dataset
from pero_training.alignment.viterbi import WILDCARD, forced_align
from pero_training.augment import model_input
from pero_training.cli import main
from pero_training.contracts import (
    AlignedSpan,
    Alignment,
    AlignmentSource,
    AlignmentStatus,
    LineBatch,
    LineRecord,
    tokens_within,
)
from pero_training.data.alignments import AlignmentSet, AlignmentWriter
from pero_training.data.batching import LineCollator
from pero_training.data.index import IndexFlags
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.records import encode_image, record_metadata
from pero_training.data.writing import DatasetError
from pero_training.models.ctc import CtcOutput
from pero_training.testing.synthetic import render_line, synthetic_lines
from pero_training.text.normalization import NormalizationPolicy

NFC = NormalizationPolicy.NFC


# Forced alignment ----------------------------------------------------------------------------------------


def _collapse(path: tuple[int, ...], blank: int) -> list[int]:
    out, previous = [], blank
    for label in path:
        if label != blank and label != previous:
            out.append(label)
        previous = label
    return out


def _brute_force(log_probs: torch.Tensor, target: list[int], blank: int) -> float | None:
    best = None
    for path in itertools.product(range(log_probs.shape[1]), repeat=log_probs.shape[0]):
        if _collapse(path, blank) == target:
            score = float(sum(log_probs[t, c] for t, c in enumerate(path)))
            best = score if best is None else max(best, score)
    return best


def test_forced_alignment_is_the_best_path() -> None:
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    for _ in range(150):
        frames, blank = int(rng.integers(1, 6)), 2
        log_probs = torch.randn(frames, 3).log_softmax(-1)
        target = [int(x) for x in rng.integers(0, 2, size=int(rng.integers(0, 4)))]
        (path,) = forced_align(log_probs[None], torch.tensor([frames]), [target], blank)
        expected = _brute_force(log_probs, target, blank)
        if expected is None:
            assert path is None
            continue
        assert path is not None and path.log_probability == pytest.approx(expected, abs=1e-4)
        # Labels occupy consecutive, ordered frame ranges; repeated labels are separated by a blank.
        for j in range(len(target)):
            assert path.starts[j] < path.ends[j]
            if j:
                assert path.ends[j - 1] <= path.starts[j]
                if target[j] == target[j - 1]:
                    assert path.ends[j - 1] < path.starts[j]


def test_wildcards_take_the_best_text_class_per_frame() -> None:
    torch.manual_seed(1)
    log_probs = torch.randn(6, 4).log_softmax(-1)
    best_text = log_probs[:, :3].amax(-1, keepdim=True)
    augmented = torch.cat([log_probs[:, :3], best_text, log_probs[:, 3:]], dim=1)  # wildcard = class 3
    for target in ([WILDCARD], [0, WILDCARD, 1], [WILDCARD, 0, WILDCARD]):
        (path,) = forced_align(log_probs[None], torch.tensor([6]), [target], 3)
        expected = _brute_force(augmented, [3 if x == WILDCARD else x for x in target], 4)
        assert path is not None and path.log_probability == pytest.approx(expected, abs=1e-4)
    # Two adjacent wildcards may be different characters: no blank is needed between them.
    (path,) = forced_align(log_probs[None, :2], torch.tensor([2]), [[WILDCARD, WILDCARD]], 3)
    assert path is not None and path.starts == (0, 1)


def test_batched_alignment_equals_single_lines() -> None:
    torch.manual_seed(2)
    log_probs = torch.randn(4, 9, 5).log_softmax(-1)
    targets = [[0, 1], [1, 1, 2], [], [3, 3, 3, 3, 3]]
    lengths = torch.tensor([9, 5, 3, 9])
    batched = forced_align(log_probs, lengths, targets, 4)
    for row in range(4):
        length = int(lengths[row])
        single = forced_align(log_probs[row : row + 1, :length], lengths[row : row + 1], [targets[row]], 4)
        assert batched[row] == single[0]
    assert batched[2] is not None and batched[2].starts == ()  # empty target: all blanks
    # Too few frames: 5 equal labels need 9 frames.
    assert forced_align(log_probs[3:4], torch.tensor([8]), [targets[3]], 4) == [None]
    assert forced_align(log_probs[:1], torch.tensor([0]), [[0]], 4) == [None]
    with pytest.raises(ValueError, match="invalid label"):
        forced_align(log_probs[:1], torch.tensor([9]), [[4]], 4)


# Text units ---------------------------------------------------------------------------------------------


def test_units_follow_normalization_groups_and_raw_offsets() -> None:
    symbols = {s: i for i, s in enumerate(["a", "é", " ", "e", "\u0301"])}.get
    # NFC composes e + U+0301 into é: one unit covering both raw code points.
    units = text_units("ae\u0301 a", symbols, NFC)
    assert [(u.raw_start, u.raw_end, u.labels) for u in units] == [
        (0, 1, (0,)),
        (1, 3, (1,)),
        (3, 4, (2,)),
        (4, 5, (0,)),
    ]
    # Identity keeps the decomposed form: one unit with the labels of the base and the mark.
    units = text_units("e\u0301", symbols, NormalizationPolicy.IDENTITY)
    assert [(u.raw_start, u.raw_end, u.labels) for u in units] == [(0, 2, (3, 4))]
    # Symbols the model lacks become wildcards, without dropping text.
    units = text_units("aßa", symbols, NFC)
    assert [u.labels for u in units] == [(0,), (WILDCARD,), (0,)] and units[1].unsupported


# Spans in crop coordinates ------------------------------------------------------------------------------

STRIDE = 2
PADDING = 32  # emulate the engine's left padding: frames start before the line


class OracleFrames:
    """CTC outputs that emit each unit's symbol at the frames whose centres lie inside the unit's known
    (synthetic) extent, as a perfectly trained model would, with the engine's padded frame layout."""

    def __init__(self, records: list[LineRecord], characters: str, line_height: int = 48) -> None:
        self.truth = {r.line_id: r for r in records}
        self.characters = tuple(characters)
        self.normalization = NFC
        self.line_height = line_height
        self.channel_order = "bgr"
        self.device = torch.device("cpu")
        self.provenance = "oracle"

    def __call__(self, batch: LineBatch) -> CtcOutput:
        offset = STRIDE / 2 - PADDING
        frames = int(tokens_within(batch.images.shape[3] + PADDING, STRIDE, offset))
        blank = len(self.characters)
        logits = torch.full((batch.batch_size, frames, blank + 1), -8.0)
        logits[:, :, blank] = 8.0
        for row, (line_id, placement) in enumerate(zip(batch.sample_ids, batch.placements, strict=True)):
            record, line_slice = self.truth[line_id], placement.slices[0]
            assert record.alignment is not None
            centres = [line_slice.input_to_crop(offset + t * STRIDE) for t in range(frames)]
            for span in record.alignment.spans:
                label = self.characters.index(record.text[span.text_start : span.text_end])
                inside = [t for t, x in enumerate(centres) if span.x_start <= x < span.x_end]
                if not inside:
                    middle = (span.x_start + span.x_end) / 2
                    inside = [min(range(frames), key=lambda t: abs(centres[t] - middle))]
                for t in inside:
                    logits[row, t, :] = -8.0
                    logits[row, t, label] = 8.0
        lengths = tokens_within(batch.context_widths() + PADDING, STRIDE, offset)
        return CtcOutput(logits, lengths, float(STRIDE), offset)


@pytest.fixture(scope="module")
def synthetic() -> list[LineRecord]:
    records = synthetic_lines(12, seed=5, max_words=5)
    records.append(render_line("letter  river", "synthetic-double-space"))  # repeated letters, two spaces
    return records


def _characters(records: list[LineRecord]) -> str:
    return "".join(sorted({c for r in records for c in r.text}))


def test_spans_partition_the_line_and_contain_each_unit(synthetic: list[LineRecord]) -> None:
    frames = OracleFrames(synthetic, _characters(synthetic))
    aligner = CtcAligner(frames.characters, NFC, frames.line_height, "oracle")
    batch = model_input(LineCollator(frames.line_height)(synthetic), "cpu")
    results = aligner.align(frames(batch), batch.texts, batch.placements)
    for record, line in zip(synthetic, results, strict=True):
        assert line.reason is None and line.cer == 0 and line.alignment.status is AlignmentStatus.ALIGNED
        assert line.alignment.source is AlignmentSource.CTC and line.alignment.provenance.endswith("oracle")
        truth, spans = record.alignment.spans, line.alignment.spans  # type: ignore[union-attr]
        assert [(s.text_start, s.text_end) for s in spans] == [(s.text_start, s.text_end) for s in truth]
        for previous, current in itertools.pairwise(spans):
            assert previous.x_end == pytest.approx(current.x_start)  # a partition: no gaps, no overlaps
        for true, span in zip(truth, spans, strict=True):
            assert span.x_start <= (true.x_start + true.x_end) / 2 <= span.x_end
            assert span.confidence is not None and span.confidence > 0.99
        # The edge margin covers the ink of the first and last units.
        assert spans[0].x_start <= truth[0].x_start and spans[-1].x_end >= truth[-1].x_end
        # Window text retrieval: a window around units 1..2 shows exactly their text.
        if len(spans) > 3:
            assert line.alignment.text_within(spans[1].x_start, spans[2].x_end) == (
                spans[1].text_start,
                spans[2].text_end,
            )


def test_failed_and_partial_lines(synthetic: list[LineRecord]) -> None:
    record = synthetic[0]
    characters = _characters(synthetic)
    frames = OracleFrames([record], characters)
    batch = model_input(LineCollator(frames.line_height)([record]), "cpu")
    output = frames(batch)

    def align(text: str, settings: AlignmentSettings | None = None) -> Any:
        aligner = CtcAligner(characters, NFC, frames.line_height, "oracle", settings)
        return aligner.align(output, [text], batch.placements)[0]

    assert align("").reason == FailureReason.EMPTY_TEXT
    assert align("x" * 400).reason == FailureReason.TOO_FEW_FRAMES
    other = "".join(reversed(record.text)) + " den rok"
    mismatch = align(other)
    assert mismatch.reason == FailureReason.RECOGNITION_MISMATCH and mismatch.recognized == record.text
    assert not mismatch.alignment.spans and mismatch.alignment.status is AlignmentStatus.FAILED
    assert align(other, AlignmentSettings(max_cer=10)).reason is None  # the check can be relaxed
    # One error is tolerated even where it exceeds max_cer.
    assert align(record.text[:-1] + ("x" if record.text[-1] != "x" else "y")).reason is None
    # Unsupported symbols become wildcards, accepted up to max_unsupported of the units.
    unknown = "\u00df" + record.text[1:]  # ß is not among the model's characters
    result = align(unknown, AlignmentSettings(max_unsupported=1.0))
    assert result.reason is None and result.unsupported == 1
    assert result.alignment.spans[0].text_end == 1 and result.alignment.status is AlignmentStatus.ALIGNED
    assert align(unknown, AlignmentSettings(max_unsupported=0.0)).reason == FailureReason.UNSUPPORTED_SYMBOLS
    # A character the image lacks (accepted by the one-error tolerance) that the path emits only in the
    # padding left of the line gets no span: its text stays uncovered, never a zero-width span.
    padded = CtcOutput(output.logits.clone(), output.lengths, output.stride, output.offset)
    extra = next(n for n, c in enumerate(characters) if c not in record.text)
    padded.logits[0, 0, extra] = 9.0  # frame 0 is centred 31 px left of the line
    assert line_crop_x(batch, padded, 0) < 0
    aligner = CtcAligner(characters, NFC, frames.line_height, "oracle")
    (outside,) = aligner.align(padded, [characters[extra] + record.text], batch.placements)
    assert outside.reason is None and outside.outside == 1 and outside.cer is not None
    assert outside.alignment.status is AlignmentStatus.PARTIAL
    assert outside.alignment.spans[0].text_start == 1
    assert all(span.x_end > span.x_start for span in outside.alignment.spans)
    # The first span starts at the crop edge, so the uncovered character lies outside every window.
    assert outside.alignment.spans[0].x_start == 0
    assert outside.alignment.text_within(0, record.width) == (1, len(record.text) + 1)
    lone = CtcAligner(characters, NFC, frames.line_height, "oracle", AlignmentSettings(max_cer=1000))
    (failed,) = lone.align(padded, [characters[extra]], batch.placements)
    assert failed.reason == FailureReason.OUTSIDE_CROP and not failed.alignment.spans
    # Low-confidence spans are dropped: their text stays uncovered (partial).
    shaky = CtcOutput(output.logits.clone(), output.lengths, output.stride, output.offset)
    blank = len(characters)
    first = int((shaky.logits[0].argmax(-1) != blank).nonzero()[0])
    shaky.logits[0, first, :] = 0.0  # a flat distribution at the first unit's first frame
    aligner = CtcAligner(characters, NFC, frames.line_height, "oracle", AlignmentSettings(min_confidence=0.9))
    (partial,) = aligner.align(shaky, [record.text], batch.placements)
    assert partial.alignment.status is AlignmentStatus.PARTIAL and partial.dropped >= 1
    assert partial.alignment.spans[0].text_start > 0


def line_crop_x(batch: LineBatch, output: CtcOutput, frame: int) -> float:
    return float(batch.placements[0].slices[0].input_to_crop(output.frame_to_input_x(frame)))


def test_infeasible_outliers_cost_nothing_and_leave_other_lines_intact(
    synthetic: list[LineRecord],
) -> None:
    # A target far beyond its frames is rejected before the batched tensors are built: 2M labels
    # would need terabytes as [lines, frames, states]. The other lines are aligned as without it.
    torch.manual_seed(3)
    log_probs = torch.randn(3, 50, 6).log_softmax(-1)
    targets = [[0, 1, 2], [1] * 2_000_000, [3, 3, 4]]
    paths = forced_align(log_probs, torch.tensor([50, 50, 40]), targets, 5)
    assert paths[1] is None
    assert paths[0] == forced_align(log_probs[:1], torch.tensor([50]), targets[:1], 5)[0]
    assert paths[2] == forced_align(log_probs[2:, :40], torch.tensor([40]), targets[2:], 5)[0]
    # Grouping by a memory budget does not change any path.
    grouped = forced_align(log_probs, torch.tensor([50, 50, 40]), [[0, 1], [2], [3, 3, 4]], 5, max_elements=1)
    assert grouped == forced_align(log_probs, torch.tensor([50, 50, 40]), [[0, 1], [2], [3, 3, 4]], 5)
    # Through the aligner: the corrupted line fails, the others align.
    frames = OracleFrames(synthetic[:3], _characters(synthetic))
    aligner = CtcAligner(frames.characters, NFC, frames.line_height, "oracle")
    batch = model_input(LineCollator(frames.line_height)(synthetic[:3]), "cpu")
    texts = [synthetic[0].text, "a" * 1_000_000, synthetic[2].text]
    results = aligner.align(frames(batch), texts, batch.placements)
    assert [r.reason for r in results] == [None, FailureReason.TOO_FEW_FRAMES, None]
    clean = aligner.align(frames(batch), batch.texts, batch.placements)
    assert results[0] == clean[0] and results[2] == clean[2]


def test_text_within_needs_complete_gap_free_text() -> None:
    spans = (AlignedSpan(0, 1, 0, 10), AlignedSpan(1, 3, 10, 20), AlignedSpan(4, 5, 25, 30))
    alignment = Alignment(AlignmentSource.CTC, AlignmentStatus.PARTIAL, spans)
    assert alignment.text_within(0, 20) == (0, 3)
    assert alignment.text_within(5, 20) == (1, 3)  # the first span is cut: not shown completely
    assert alignment.text_within(0, 30) is None  # text 3..4 is uncovered between the spans
    assert alignment.text_within(21, 24) is None


# Alignment sets -----------------------------------------------------------------------------------------


def _dataset(path: Path, records: list[LineRecord]) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png")
    prepared = [(record_metadata(r), encode_image(r.image, "png")) for r in records]
    write_units([("page", prepared, {"written": len(prepared)})], writer)
    writer.close({})
    return LineDataset(path)


def test_alignment_sets_overlay_datasets_and_resume(tmp_path: Path, synthetic: list[LineRecord]) -> None:
    dataset = _dataset(tmp_path / "data", synthetic)
    assert dataset.index.has_flags(IndexFlags.FULLY_ALIGNED).all()  # the synthetic ground truth
    frames = OracleFrames(synthetic, _characters(synthetic))
    samples = np.arange(len(dataset))
    calls: list[int] = []

    def interrupt(done: int, total: int) -> None:
        calls.append(done)
        if len(calls) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        align_dataset(dataset, frames, tmp_path / "set", samples, chunk_lines=4, progress=interrupt)
    assert not (tmp_path / "set/alignments.json").exists()
    with pytest.raises(FileExistsError, match="resume"):
        align_dataset(dataset, frames, tmp_path / "set", samples, chunk_lines=4)
    with pytest.raises(FileExistsError, match="settings differ"):
        align_dataset(dataset, frames, tmp_path / "set", samples, chunk_lines=5, resume=True)
    # A resumed run must see the same dataset order, the same samples and the same batching.
    swapped = _dataset(tmp_path / "swapped", [synthetic[1], synthetic[0], *synthetic[2:]])
    with pytest.raises(FileExistsError, match="dataset_order"):
        align_dataset(swapped, frames, tmp_path / "set", samples, chunk_lines=4, resume=True)
    with pytest.raises(FileExistsError, match="samples_digest"):
        align_dataset(dataset, frames, tmp_path / "set", samples[::-1].copy(), chunk_lines=4, resume=True)
    with pytest.raises(FileExistsError, match="max_samples"):
        align_dataset(dataset, frames, tmp_path / "set", samples, chunk_lines=4, resume=True, max_samples=7)
    resumed: list[int] = []
    summary = align_dataset(
        dataset,
        frames,
        tmp_path / "set",
        samples,
        chunk_lines=4,
        resume=True,
        progress=lambda done, total: resumed.append(done),
    )
    assert resumed == [12, 13]  # the two committed chunks were not aligned again
    assert summary["lines"] == len(synthetic) and summary["statuses"] == {"aligned": len(synthetic)}
    with pytest.raises(FileExistsError, match="finished"):
        align_dataset(dataset, frames, tmp_path / "set", samples, chunk_lines=4, resume=True)

    aligned = LineDataset(tmp_path / "data", alignments=tmp_path / "set")
    for sample, record in enumerate(synthetic):
        alignment = aligned[sample].alignment
        assert alignment is not None and alignment.source is AlignmentSource.CTC
        assert dataset[sample].alignment == record.alignment  # the dataset itself is unchanged
    assert (aligned.index["alignment"] == 1 + list(AlignmentSource).index(AlignmentSource.CTC)).all()
    assert aligned.index.has_flags(IndexFlags.FULLY_ALIGNED).all()
    entry = aligned.alignments.entry(0)  # type: ignore[union-attr]
    assert entry is not None and entry["report"]["cer"] == 0 and entry["line_id"] == synthetic[0].line_id
    # The overlay survives pickling into DataLoader workers.
    import pickle

    assert pickle.loads(pickle.dumps(aligned))[3].alignment == aligned[3].alignment


def test_alignment_sets_belong_to_one_dataset(
    tmp_path: Path, synthetic: list[LineRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path / "data", synthetic)
    frames = OracleFrames(synthetic, _characters(synthetic))
    align_dataset(dataset, frames, tmp_path / "set", np.arange(3))  # a subset: others keep their own
    aligned = LineDataset(tmp_path / "data", alignments=tmp_path / "set")
    assert aligned[0].alignment.source is AlignmentSource.CTC  # type: ignore[union-attr]
    assert aligned[5].alignment == synthetic[5].alignment
    assert aligned.index["alignment"][5] == 1 + list(AlignmentSource).index(AlignmentSource.SYNTHETIC)
    other = _dataset(tmp_path / "other", synthetic[:-1])
    with pytest.raises(ValueError, match="another dataset"):
        LineDataset(other.path, alignments=tmp_path / "set")
    # The same records in another order: refused before any overlay (the index is keyed by position) ...
    swapped = _dataset(tmp_path / "swapped", [synthetic[1], synthetic[0], *synthetic[2:]])
    assert swapped.content_fingerprint == dataset.content_fingerprint
    with pytest.raises(ValueError, match="another order"):
        LineDataset(swapped.path, alignments=tmp_path / "set")
    # ... and entries still name their line, which is checked whenever a record is read.
    monkeypatch.setattr(AlignmentSet, "check_dataset", lambda *args: None)
    reordered = LineDataset(swapped.path, alignments=tmp_path / "set")
    with pytest.raises(DatasetError, match="in the alignment set"):
        reordered[0]
    monkeypatch.undo()
    with pytest.raises(FileNotFoundError, match="alignment set"):
        AlignmentSet(tmp_path / "missing")
    writer = AlignmentWriter(tmp_path / "set2", dataset, {})
    writer.write_chunk(0, [], {})
    with pytest.raises(DatasetError, match="already committed"):
        writer.write_chunk(0, [], {})


def test_alignment_sets_enter_the_data_fingerprint_but_may_move(
    tmp_path: Path, synthetic: list[LineRecord]
) -> None:
    import shutil

    from pero_training.config import load_config
    from pero_training.data.mixture import DatasetMixture
    from pero_training.training.trainer import resume_changes

    dataset = _dataset(tmp_path / "data", synthetic)
    frames = OracleFrames(synthetic, _characters(synthetic))
    align_dataset(dataset, frames, tmp_path / "set", np.arange(len(synthetic)))
    align_dataset(dataset, frames, tmp_path / "subset", np.arange(3))
    shutil.copytree(tmp_path / "set", tmp_path / "moved")
    fingerprint = AlignmentSet(tmp_path / "set").fingerprint()
    assert AlignmentSet(tmp_path / "moved").fingerprint() == fingerprint  # content, not the path
    assert AlignmentSet(tmp_path / "subset").fingerprint() != fingerprint

    def mixture(alignments: str | None) -> str:
        path = None if alignments is None else tmp_path / alignments
        return DatasetMixture({"d": LineDataset(tmp_path / "data", alignments=path)}).fingerprint()

    assert mixture("set") == mixture("moved") != mixture("subset")
    assert mixture(None) not in (mixture("set"), mixture("subset"))

    def config(alignments: str) -> Any:
        entry = f"{{name: d, path: {tmp_path / 'data'}, alignments: {tmp_path / alignments}}}"
        return load_config(None, [f"data.datasets=[{entry}]"])

    assert resume_changes(config("set"), config("moved")) == []  # moving is allowed; content is checked


# Real models --------------------------------------------------------------------------------------------


def _rendered_dataset(path: Path) -> LineDataset:
    from pero_training.testing.datasets import rendered_units

    writer = ShardedLmdbWriter(path, "png")
    write_units(rendered_units(10, height=24, seed=4, split="train", name="fx"), writer)
    writer.close({})
    return LineDataset(path)


def test_cli_aligns_with_a_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from test_export import _model

    from pero_training.models.bundle import save_bundle

    config, tokenizer, model = _model()
    save_bundle(tmp_path / "bundle", config, tokenizer, model)
    _rendered_dataset(tmp_path / "data")
    # An untrained model reads nothing: lines fail the recognition check ...
    code = main(
        [
            "data",
            "align",
            str(tmp_path / "data"),
            "--model",
            str(tmp_path / "bundle"),
            "--output",
            str(tmp_path / "set"),
            "--device",
            "cpu",
            "--workers",
            "0",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert code == 0 and summary["lines"] == 10
    assert set(summary["failure_reasons"]) == {"recognition_mismatch"} and summary["statuses"]["failed"] >= 5
    # ... unless the check is disabled; then its alignments are valid, if meaningless.
    code = main(
        [
            "data",
            "align",
            str(tmp_path / "data"),
            "--model",
            str(tmp_path / "bundle"),
            "--output",
            str(tmp_path / "set2"),
            "--device",
            "cpu",
            "--workers",
            "0",
            "--max-cer",
            "1000",
        ]
    )
    assert code == 0 and json.loads(capsys.readouterr().out)["statuses"] == {"aligned": 10}
    meta = json.loads((tmp_path / "set2/alignments.json").read_text())
    assert meta["settings"]["aligner"].startswith("ctc-forced@1 model=bundle weights=")
    dataset = LineDataset(tmp_path / "data", alignments=tmp_path / "set2")
    for sample in range(len(dataset)):
        record = dataset[sample]
        assert record.alignment is not None and record.alignment.spans[-1].text_end == len(record.text)
    assert main(["data", "stats", str(tmp_path / "data"), "--alignments", str(tmp_path / "set2")]) == 0
    assert json.loads(capsys.readouterr().out)["alignment_set"]["entries"] == 10
    preview = tmp_path / "preview.png"
    args = ["data", "align-preview", str(tmp_path / "data"), "--alignments", str(tmp_path / "set")]
    assert main([*args, "--output", str(preview), "--lines", "3", "--status", "failed"]) == 0
    assert preview.stat().st_size > 0
    args[-1] = str(tmp_path / "set2")
    assert main([*args, "--output", str(preview), "--status", "failed"]) == 2  # none in this set
    capsys.readouterr()
    # A model whose output is not CTC is refused.
    assert (
        main(
            [
                "data",
                "align",
                str(tmp_path / "data"),
                "--model",
                str(tmp_path / "missing"),
                "--output",
                str(tmp_path / "set3"),
                "--device",
                "cpu",
            ]
        )
        == 2
    )


def test_model_frames_match_the_model(tmp_path: Path) -> None:
    from test_export import _model

    from pero_training.models.bundle import save_bundle

    config, tokenizer, model = _model()
    save_bundle(tmp_path / "bundle", config, tokenizer, model)
    dataset = _rendered_dataset(tmp_path / "data")
    frames = ModelFrames(tmp_path / "bundle")
    batch = model_input(LineCollator(frames.line_height)(dataset.__getitems__(range(4))), "cpu")
    output = frames(batch)
    with torch.no_grad():
        expected = model(batch.images, batch.context_widths())
    assert torch.equal(output.logits, expected.logits) and torch.equal(output.lengths, expected.lengths)
    assert frames.characters == tuple(tokenizer.vocabulary.symbols) and frames.line_height == 24


JIT = hasattr(torch.jit, "script")


@pytest.mark.skipif(not JIT, reason="needs a torch with TorchScript (< 2.16)")
def test_engine_frames_cover_each_line_and_its_padding(tmp_path: Path) -> None:
    from test_export import _model

    from pero_training.models.pero import LINE_PADDING, SUBSAMPLING, export_pero_engine

    config, tokenizer, model = _model()
    export_pero_engine(tmp_path / "engine", config, tokenizer, model)
    dataset = _rendered_dataset(tmp_path / "data")
    frames = EngineFrames(tmp_path / "engine/ocr_engine.json")
    assert frames.normalization is NFC and frames.provenance.startswith("engine=engine config=")
    batch = model_input(LineCollator(frames.line_height)(dataset.__getitems__(range(6))), "cpu")
    output = frames(batch)
    for row, width in enumerate(batch.context_widths().tolist()):
        # Frames centred before the end of the line's right padding, in line coordinates.
        centres = [SUBSAMPLING / 2 - LINE_PADDING + SUBSAMPLING * t for t in range(output.logits.shape[1])]
        expected = sum(1 for x in centres if x < width + LINE_PADDING)
        assert int(output.lengths[row]) == expected
    assert output.offset == SUBSAMPLING / 2 - LINE_PADDING and output.stride == SUBSAMPLING
    summary = align_dataset(
        dataset, frames, tmp_path / "set", np.arange(len(dataset)), AlignmentSettings(max_cer=1000)
    )
    # An untrained engine emits some units in the padding: those lines are partial, never degenerate.
    assert sum(summary["statuses"].values()) == len(dataset) and "failed" not in summary["statuses"]
    aligned = LineDataset(dataset.path, alignments=tmp_path / "set")
    for sample in range(len(aligned)):
        record = aligned[sample]
        assert record.alignment is not None
        assert all(0 <= s.x_start < s.x_end <= record.width for s in record.alignment.spans)


# PERO OCR's own forced alignment ------------------------------------------------------------------------

PERO_PYTHON = os.environ.get("PERO_OCR_PYTHON")
_PERO_ALIGN = """
import json, sys
import numpy as np
from pero_ocr.core.force_alignment import force_align
data = np.load(sys.argv[1])
targets = json.loads(sys.argv[2])
result = [
    [int(p) for p in force_align(-data[f"line_{n}"], target, int(sys.argv[3]), return_seq_positions=True)]
    for n, target in enumerate(targets)
]
print(json.dumps(result))
"""


@pytest.mark.skipif(not PERO_PYTHON, reason="set PERO_OCR_PYTHON to the Python of a pero-ocr 0.8.0 install")
def test_forced_alignment_equals_pero_ocr(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    blank, lines = 5, []
    targets = [[0, 1, 1, 2], [3], [4, 4, 4], [0, 1, 2, 3, 4, 0, 1]]
    for target in targets:
        frames = int(rng.integers(2 * len(target) + 1, 4 * len(target) + 4))
        logits = rng.normal(size=(frames, blank + 1)) * 3  # peaked: ties are unlikely
        lines.append(torch.tensor(logits).log_softmax(-1).float())
    np.savez(tmp_path / "lp.npz", **{f"line_{n}": lp.double().numpy() for n, lp in enumerate(lines)})
    run = subprocess.run(
        [
            str(PERO_PYTHON),
            "-I",
            "-c",
            _PERO_ALIGN,
            str(tmp_path / "lp.npz"),
            json.dumps(targets),
            str(blank),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    expected = json.loads(run.stdout)
    length = max(len(lp) for lp in lines)
    padded = torch.stack([torch.nn.functional.pad(lp, (0, 0, 0, length - len(lp))) for lp in lines])
    paths = forced_align(padded, torch.tensor([len(lp) for lp in lines]), targets, blank)
    for path, positions, line in zip(paths, expected, lines, strict=True):
        assert path is not None
        ours = [-1] * len(line)
        for label, (start, end) in enumerate(zip(path.starts, path.ends, strict=True)):
            ours[start:end] = [label] * (end - start)
        assert ours == positions
