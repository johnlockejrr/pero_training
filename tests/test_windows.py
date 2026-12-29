"""Multi-line windows: the label is exactly what the image shows, unreliable text is never shown, and the
draws are deterministic."""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.augment import RecordAugmenter
from pero_training.cli import main
from pero_training.config import AugmentationConfig
from pero_training.contracts import (
    AlignedSpan,
    Alignment,
    AlignmentSource,
    AlignmentStatus,
    LineRecord,
)
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.records import encode_image, record_metadata
from pero_training.data.windows import (
    PageWindows,
    Window,
    WindowCollator,
    WindowRejected,
    WindowSettings,
    build_window,
    safe_cuts,
)
from pero_training.testing.synthetic import synthetic_lines

HEIGHT = 40
SETTINGS = WindowSettings(width=420, gap=20, line_height=HEIGHT, min_confidence=0.0)


def ctc_like(record: LineRecord, rng: np.random.Generator | None = None, error: float = 0.0) -> LineRecord:
    """The record with spans that partition the line, as CTC alignment gives: boundaries in the middle
    between the exact ink extents, moved by up to ``error`` pixels."""
    assert record.alignment is not None
    spans = list(record.alignment.spans)
    for i in range(1, len(spans)):
        boundary = (spans[i - 1].x_end + spans[i].x_start) / 2
        if rng is not None:
            boundary += rng.uniform(-error, error)
        boundary = min(max(boundary, spans[i - 1].x_start), spans[i].x_end)
        spans[i - 1] = dataclasses.replace(spans[i - 1], x_end=boundary, confidence=0.9)
        spans[i] = dataclasses.replace(spans[i], x_start=boundary, confidence=0.9)
    alignment = dataclasses.replace(record.alignment, source=AlignmentSource.CTC, spans=tuple(spans))
    return dataclasses.replace(record, alignment=alignment)


def page(count: int = 12, seed: int = 0) -> list[LineRecord]:
    """Exactly aligned rendered lines of one page (min. 3 words, so that every line has cuts)."""
    lines = synthetic_lines(count, seed=seed, min_words=3, lines_per_document=count)
    return [dataclasses.replace(r, page_id="p0", split="train", source="synthetic") for r in lines]


def write(path: Path, pages: list[list[LineRecord]]) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png")
    units = [
        (f"u{n}", [(record_metadata(r), encode_image(r.image, "png")) for r in records], {})
        for n, records in enumerate(pages)
    ]
    write_units(units, writer)
    writer.close({})
    return LineDataset(path)


def check_label(window: Window, exact: dict[str, LineRecord], settings: WindowSettings = SETTINGS) -> int:
    """Every character of the shown lines is either in the label and completely in the image, or in
    neither. Returns the number of cut edges."""
    lines = window.text.split(settings.separator)
    assert len(lines) == len(window.placement.slices)
    cuts = 0
    for piece, text in zip(window.placement.slices, lines, strict=True):
        record = exact[piece.line_id]
        assert record.alignment is not None
        assert text == record.text[piece.text_start : piece.text_end] and text.strip()
        shown = "".join(
            record.text[s.text_start : s.text_end]
            for s in record.alignment.spans
            if record.text[s.text_start : s.text_end].strip()
            and s.x_start >= piece.crop_start
            and s.x_end <= piece.crop_end
        )
        assert shown == "".join(text.split())
        for span in record.alignment.spans:
            if record.text[span.text_start : span.text_end].strip():
                outside = span.x_end <= piece.crop_start or span.x_start >= piece.crop_end
                assert outside or (span.x_start >= piece.crop_start and span.x_end <= piece.crop_end)
        cuts += (not piece.starts_line) + (not piece.ends_line)
    return cuts


@pytest.mark.parametrize("error", [0.0, 4.0])
def test_labels_match_the_image_exactly(error: float) -> None:
    exact = page()
    rng = np.random.default_rng(0)
    records = [ctc_like(r, rng, error) for r in exact]
    by_id = {r.line_id: r for r in exact}
    windows = cuts = 0
    for first in range(len(records) - 1):
        for start in np.linspace(0, 0.95, 12):
            try:
                window = build_window(records[first:], float(start), SETTINGS)
            except WindowRejected as rejected:
                assert rejected.reason == "too_few_lines"
                continue
            windows += 1
            cuts += check_label(window, by_id)
            assert window.image.shape == (HEIGHT, window.placement.context_width, 3)
            assert window.placement.context_width <= SETTINGS.width
    assert windows > 60 and cuts > 60


def test_window_pixels_and_placement() -> None:
    records = page(4)
    window = build_window([ctc_like(r) for r in records], 0.0, dataclasses.replace(SETTINGS, width=5000))
    assert window.text == "\n".join(r.text for r in records)
    x = 0
    for record, piece in zip(records, window.placement.slices, strict=True):
        assert piece.starts_line and piece.ends_line and piece.input_start == x
        assert np.array_equal(window.image[:, x : x + record.width], record.image)
        x += record.width
        assert np.all(window.image[:, x : x + SETTINGS.gap] == 0)
        x += SETTINGS.gap
    assert window.placement.context_width == x - SETTINGS.gap
    # Another line height: pieces are resized, and the placement maps crop to input columns exactly.
    scaled = build_window(records, 0.0, WindowSettings(width=5000, line_height=20))
    assert scaled.image.shape[0] == 20
    for piece in scaled.placement.slices:
        assert piece.input_end == round(piece.input_end) and piece.scale == pytest.approx(0.5, abs=0.01)


def test_cuts_are_only_in_reliable_spaces() -> None:
    #       a      b    ' '     c     d   ' '  e
    edges = [0, 10, 20, 40, 50, 60, 64, 80]
    text = "ab cd e"

    def line(confidence: float = 0.9, **changes: object) -> LineRecord:
        spans = tuple(
            AlignedSpan(i, i + 1, float(edges[i]), float(edges[i + 1]), confidence if i == 1 else 0.9)
            for i in range(len(text))
        )
        alignment = Alignment(AlignmentSource.CTC, AlignmentStatus.ALIGNED, spans)
        image = np.zeros((HEIGHT, 80, 3), dtype=np.uint8)
        return LineRecord("l", image, text, alignment=dataclasses.replace(alignment, **changes))  # type: ignore[arg-type]

    settings = WindowSettings(line_height=HEIGHT)
    assert safe_cuts(line(), settings).tolist() == [30]  # the second space is narrower than two margins
    assert safe_cuts(line(), dataclasses.replace(settings, edge_margin=0.05)).tolist() == [30, 62]
    assert safe_cuts(line(confidence=0.4), settings).tolist() == []
    # Word spans do not cover the space; uncovered text between spans gives no cut.
    full = line().alignment
    assert full is not None
    words = (AlignedSpan(0, 2, 0, 20), AlignedSpan(3, 5, 40, 60))
    assert safe_cuts(line(spans=words, status=AlignmentStatus.PARTIAL), settings).tolist() == [30]
    hole = (full.spans[0], *full.spans[2:])
    assert safe_cuts(line(spans=hole, status=AlignmentStatus.PARTIAL), settings).tolist() == []


def _without(record: LineRecord, start: int, end: int) -> LineRecord:
    """The alignment without the spans of text ``[start, end)``."""
    assert record.alignment is not None
    spans = tuple(s for s in record.alignment.spans if s.text_end <= start or s.text_start >= end)
    alignment = dataclasses.replace(record.alignment, spans=spans, status=AlignmentStatus.PARTIAL)
    return dataclasses.replace(record, alignment=alignment)


def test_windows_showing_unreliable_text_are_rejected() -> None:
    first, second, third = (ctc_like(r) for r in page(3))
    wide = dataclasses.replace(SETTINGS, width=5000)
    failed = Alignment(AlignmentSource.CTC, AlignmentStatus.FAILED)
    unusable = [
        (dataclasses.replace(second, alignment=None), "no_alignment"),
        (dataclasses.replace(second, alignment=failed), "no_alignment"),
        (_without(second, 2, 3), "uncovered_text"),  # a character inside the line
        (_without(second, 0, 1), "uncovered_text"),  # may be visible left of the first span
        (_without(second, len(second.text) - 1, len(second.text)), "uncovered_text"),
    ]
    for line, reason in unusable:
        with pytest.raises(WindowRejected) as rejected:
            build_window([first, line, third], 0.0, wide)
        assert rejected.value.reason == reason
        # Also as the only cut-off line at the end, and even though the line fits as a whole.
        with pytest.raises(WindowRejected):
            build_window([first, line], 0.0, wide)
        # It does no harm where it is not shown.
        room = first.width + SETTINGS.gap + third.width
        assert build_window([first, third, line], 0.0, dataclasses.replace(wide, width=room)).text == (
            f"{first.text}\n{third.text}"
        )


def test_character_outside_the_crop_is_not_in_the_label() -> None:
    first, second = (ctc_like(r) for r in page(2))
    assert second.alignment is not None
    last = second.alignment.spans[-1]
    assert last.text_end == len(second.text)
    # The aligner placed a final character beyond the crop: the previous span ends at the crop end.
    spans = (*second.alignment.spans[:-1], dataclasses.replace(last, x_end=float(second.width)))
    text = second.text + "."
    alignment = dataclasses.replace(second.alignment, spans=spans, status=AlignmentStatus.PARTIAL)
    cropped = dataclasses.replace(second, text=text, alignment=alignment)
    window = build_window([first, cropped], 0.0, dataclasses.replace(SETTINGS, width=5000))
    assert window.text == f"{first.text}\n{second.text}"
    assert not window.placement.slices[1].ends_line


def test_page_windows_are_deterministic_and_stay_on_one_page(tmp_path: Path) -> None:
    exact = [page(8, seed) for seed in range(3)]
    pages = [
        [dataclasses.replace(ctc_like(r), page_id=f"p{n}", split="train" if n else "val") for r in records]
        for n, records in enumerate(exact)
    ]
    del pages[2][3]  # a missing line separates its neighbours
    dataset = write(tmp_path / "d", pages)
    train = np.flatnonzero(dataset.index["split"] == dataset.splits.index("train"))
    windows = PageWindows(dataset, SETTINGS, train, seed=3)
    by_id = {r.line_id: r for records in exact for r in records}
    position = {r.line_id: (r.page_id, r.reading_order) for records in pages for r in records}
    draws = [windows.draw(n) for n in range(60)]
    starts = set()
    for draw in draws:
        check_label(draw.window, by_id)
        shown = [position[piece.line_id] for piece in draw.window.placement.slices]
        assert len(shown) >= 2 and {p for p, _ in shown} <= {"p1", "p2"}
        assert all(a[0] == b[0] and b[1] == a[1] + 1 for a, b in itertools.pairwise(shown))  # type: ignore[operator]
        starts.add(draw.window.placement.slices[0].starts_line)
    assert starts == {True, False}
    again = PageWindows(dataset, SETTINGS, train, seed=3)
    assert np.array_equal(again[7].image, draws[7].window.image) and again[7].text == draws[7].window.text
    other = PageWindows(dataset, SETTINGS, train, seed=4)
    assert any(other[n].sample_id != draws[n].window.sample_id for n in range(5))
    with pytest.raises(ValueError, match="consecutive"):
        PageWindows(dataset, SETTINGS, train[:1])


def test_augmented_windows_keep_their_labels(tmp_path: Path) -> None:
    exact = page(10)
    dataset = write(tmp_path / "d", [[ctc_like(r) for r in exact]])
    config = AugmentationConfig.model_validate(
        {"geometry": {"probability": 1.0, "horizontal_scale": 1.2, "stretch": 0.1}}
    )
    windows = PageWindows(dataset, SETTINGS, seed=1, augment=RecordAugmenter(config))
    ink = 0
    for number in range(30):
        window = windows[number]
        for piece, text in zip(window.placement.slices, window.text.split("\n"), strict=True):
            assert text in next(r.text for r in exact if r.line_id == piece.line_id)
            # A cut runs through a space: its columns are blank.
            for edge, cut in (
                (piece.input_start, not piece.starts_line),
                (piece.input_end - 1, not piece.ends_line),
            ):
                if cut:
                    ink += 1
                    assert window.image[:, round(edge)].min() > 200
    assert ink > 10


def test_draws_without_acceptable_windows_fail(tmp_path: Path) -> None:
    dataset = write(tmp_path / "d", [[dataclasses.replace(r, alignment=None) for r in page(4)]])
    with pytest.raises(RuntimeError, match="'no_alignment': 5"):
        PageWindows(dataset, dataclasses.replace(SETTINGS, width=5000, min_lines=1), max_attempts=5)[0]


def test_collation_pads_to_the_window_width() -> None:
    records = [ctc_like(r) for r in page(6)]
    windows = [build_window(records[i:], 0.0, SETTINGS) for i in (0, 2)]
    batch = WindowCollator(SETTINGS)(windows)
    assert batch.images.shape == (2, 3, HEIGHT, SETTINGS.width)
    assert batch.texts == tuple(w.text for w in windows)
    for row, window in enumerate(windows):
        width = window.placement.context_width
        assert batch.context_widths()[row] == width and bool((batch.images[row, :, :, width:] == 0).all())
        assert np.array_equal(batch.images[row, :, :, :width].permute(1, 2, 0).numpy(), window.image)
        content = batch.content_mask()[row].numpy()
        assert content.sum() == sum(round(s.input_end - s.input_start) for s in window.placement.slices)
    rgb = WindowCollator(SETTINGS, "rgb")(windows)
    assert bool((rgb.images == batch.images.flip(1)).all())


def test_window_preview_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path / "d", [[ctc_like(r) for r in page(8)]])
    output = tmp_path / "windows.png"
    args = ["data", "window-preview", str(tmp_path / "d"), "--output", str(output), "--windows", "3"]
    assert main([*args, "--width", "600", "--scale", "1", "-o", "preprocessing.line_height=40"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["windows"] == 3 and summary["lines_per_window"] >= 2 and summary["filled"] <= 1
    assert cv2.imread(str(output)).shape == (3 * (2 * 40 + 6), 600, 3)
    assert main([*args, "--split", "nope"]) == 2
    capsys.readouterr()
    for option in ("--windows", "--width", "--scale"):
        assert main([*args, option, "0"]) == 2
        assert capsys.readouterr().err.startswith("error: ")
