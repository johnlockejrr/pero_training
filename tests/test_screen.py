"""CTC screening of transcriptions (pero_training.alignment.screen) and the screened export."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.alignment.ctc import CtcAligner
from pero_training.alignment.export import export_screened, trimmed_record
from pero_training.alignment.run import align_dataset
from pero_training.alignment.screen import DropReason, ScreenSettings, Verdict, screen_line
from pero_training.augment import model_input
from pero_training.cli import ScreenDefaults, main
from pero_training.contracts import CropGeometry, LineRecord
from pero_training.data.alignments import AlignmentSet
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.records import encode_image, record_metadata
from pero_training.data.stats import validate_dataset
from pero_training.prepare.transform import CurvedLineTransform
from pero_training.testing.oracle import OracleFrames
from pero_training.testing.synthetic import render_line

SETTINGS = ScreenSettings(threshold=5.0, window=5, min_bad=3, min_kept=0.5)

# Each unit of TEXT is emitted at one frame, two frames apart, starting at frame 10; the model reads
# the letters there (classes >= 0) and nothing else (-1).
TEXT = "abc def ghi jkl"
FRAMES = 60


def unit_frame(i: int) -> int:
    return 10 + 2 * i


def screen(
    text: str = TEXT,
    bad: str = "",
    extra: tuple[int, ...] = (),
    unread: str = "",
    unchecked: str = "",
    edge: float = 0.0,
) -> tuple[str, str | None, object, object]:
    """Screen ``text`` with the units at the positions in ``bad`` wrong, the model reading characters the
    reference lacks at the frames ``extra`` and nothing at the units marked in ``unread``, and the units
    marked in ``unchecked`` wildcards."""
    regret = np.zeros(FRAMES)
    reads = np.full(FRAMES, -1)
    emissions, spaces, ranges = [], [], []
    for i, c in enumerate(text):
        frame = unit_frame(i)
        emissions.append((frame, frame + 1))
        spaces.append(c == " ")
        ranges.append((i, i + 1))
        if c != " " and unread[i : i + 1] != "x":
            reads[frame] = ord(c)
    for i in (i for i, c in enumerate(bad) if c == "x"):
        regret[unit_frame(i)] = 9.0
    for frame in extra:
        regret[frame] = 9.0
        reads[frame] = 1
    flags = [unchecked[i : i + 1] == "x" for i in range(len(text))]
    result = screen_line(
        regret, reads, emissions, spaces, ranges, lambda f: 10.0 * f, 600.0, SETTINGS, edge, flags
    )
    return result.verdict, result.reason, result.text_range, result.x_range


def test_screening_verdicts() -> None:
    assert screen()[0] == Verdict.KEEP
    assert screen(bad="     x")[0] == Verdict.KEEP  # a single wrong character is tolerated
    assert screen(bad="    xxx")[:2] == (Verdict.DROP, DropReason.INNER_ERROR)
    # The first word is wrong: cut after the space that follows it, halfway between "c" and "d".
    verdict, _, text_range, x_range = screen(bad="xxx")
    assert (verdict, text_range) == (Verdict.TRIM, (4, 15))
    assert x_range == (pytest.approx(10.0 * (unit_frame(2) + unit_frame(4)) / 2), 600.0)
    # The image shows three more characters behind the text: keep the text, cut the crop behind "l".
    verdict, _, text_range, x_range = screen(extra=(44, 46, 48))
    assert (verdict, text_range) == (Verdict.TRIM, (0, 15))
    assert x_range == (0.0, pytest.approx(10.0 * (unit_frame(14) + 44) / 2))
    assert screen(extra=(17,))[0] == Verdict.KEEP  # one extra character only
    assert screen(bad="x" * 15)[:2] == (Verdict.DROP, DropReason.WHOLE_LINE)
    # The first two and the last word wrong: only "ghi" (a quarter of the letters) would remain.
    assert screen(bad="xxx xxx     xxx")[:2] == (Verdict.DROP, DropReason.TOO_MUCH_TRIMMED)
    assert screen("abcdefghi", bad="xxx")[:2] == (Verdict.DROP, DropReason.NO_WORD_BOUNDARY)


def test_missing_words_are_found_between_characters() -> None:
    regret = np.zeros(FRAMES)
    reads = np.full(FRAMES, -1)
    text = "abc def"
    emissions = [(10, 11), (12, 13), (14, 15), (30, 31), (32, 33), (34, 35), (36, 37)]
    for f in (10, 12, 14, 32, 34, 36):
        reads[f] = 5
    for f in (18, 20, 22, 24):  # a word the model reads, the reference lacks (the path has blanks)
        reads[f], regret[f] = 7 + f, 9.0
    result = screen_line(
        regret, reads, emissions, [c == " " for c in text], [(i, i + 1) for i in range(7)],
        float, 60.0, SETTINGS,
    )  # fmt: skip
    assert (result.verdict, result.reason) == (Verdict.DROP, DropReason.INNER_ERROR)


def test_cli_defaults_match_the_settings() -> None:
    d = ScreenSettings()
    cli = ScreenDefaults
    assert (cli.threshold, cli.window, cli.min_bad, cli.min_kept) == (
        d.threshold,
        d.window,
        d.min_bad,
        d.min_kept,
    )


def test_cuts_keep_a_margin_and_ignore_removed_text() -> None:
    # "ghi" is transcribed but not in the image: the path places it right behind "def", where the model
    # reads nothing. The crop is not cut there (no ink follows), only the text.
    assert screen("abc def ghi", bad="        xxx", unread="        xxx", edge=3) == (
        Verdict.TRIM, None, (0, 7), (0.0, 600.0)
    )  # fmt: skip
    # The image shows other text there: the cut is halfway, but at least ``edge`` frames behind "f"
    # (frame 22), and never beyond the ink read at frame 26.
    assert screen("abc def ghi", bad="        xxx")[3] == (0.0, 240.0)
    assert screen("abc def ghi", bad="        xxx", edge=3)[3] == (0.0, 255.0)
    assert screen("abc def ghi", bad="        xxx", edge=9)[3] == (0.0, 255.0)
    # The same at the start: "abc" is misread, "def" starts at frame 18, ink is read up to frame 14.
    assert screen("abc def ghi", bad="xxx", edge=3)[3] == (145.0, 600.0)


def test_symbols_the_model_lacks_are_not_judged() -> None:
    # Three bad characters in a row make a run, unless they are wildcards: those cannot be judged.
    assert screen("abc def ghi", bad="    xxx")[0] == Verdict.DROP
    assert screen("abc def ghi", bad="    xxx", unchecked="    xxx")[:2] == (Verdict.KEEP, None)


def test_lines_with_too_many_unsupported_symbols_get_no_verdict(
    lines: tuple[list[LineRecord], list[LineRecord]],
) -> None:
    truth, given = lines
    frames = OracleFrames(truth, "".join(sorted({c for t in TRUE + GIVEN for c in t})))
    aligner = CtcAligner(frames.characters, frames.normalization, frames.line_height, "oracle")
    batch = model_input(LineCollator(frames.line_height)(given[:1]), "cpu")
    [line] = aligner.align(frames(batch), ["river ☃☃☃☃☃ house bridge"], batch.placements)
    assert line.reason == "unsupported_symbols" and line.screening is None


def test_trimmed_record_describes_the_cut_crop(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    page = rng.integers(0, 255, (300, 900, 3), dtype=np.uint8)
    page = cv2.GaussianBlur(page, (0, 0), 3)  # smooth, so that resampling differences stay small
    transform = CurvedLineTransform(
        np.array([[50.0, 150.0], [400.0, 140.0], [850.0, 160.0]]), top=30.0, height=48, baseline_row=36.0,
        margin_rows=12, margin_columns=6,
    )  # fmt: skip
    geometry = CropGeometry("curved-arc@1", 900, 300, {**transform.to_params(), "heights": [30.0, 8.0]})
    record = LineRecord(
        "l", transform.crop(page), "abc def", source="s", split="train", geometry=geometry, margins=(12, 6)
    )
    metadata, pixels = trimmed_record(
        record_metadata(record), encode_image(record.image, "png"), (0, 3), (40.3, 150.7)
    )
    assert metadata["margins"] == [12, 0] and metadata["text"] == "abc"
    params = metadata["geometry"]["transform"]
    assert (
        params["margin_columns"] == 0
        and params["trimmed_from"] == [40, 151]
        and params["heights"] == [30.0, 8.0]
    )
    trimmed = CurvedLineTransform.from_params(params)
    assert (trimmed.crop_height, trimmed.crop_width) == pixels.shape[:2]
    # Column u of the trimmed crop is column 40 + u of the original plain crop.
    original = transform.center[6 + 40 : 6 + 151]
    assert np.abs(trimmed.center - original).max() < 0.05
    assert np.abs(trimmed.crop(page).astype(int) - pixels.astype(int)).mean() < 1.0
    # A dataset of trimmed records passes the validation of margins and geometry.
    cut = dataclasses.replace(
        record, text="abc", image=pixels, margins=(12, 0),
        geometry=dataclasses.replace(geometry, transform=params),
    )  # fmt: skip
    dataset = _dataset(tmp_path / "trimmed", [cut])
    assert validate_dataset(dataset)["problems"] == 0


TRUE = [
    "river stone house bridge",
    "river stone house bridge",
    "river stone house bridge",
    "stone house bridge river",
]
GIVEN = [
    "river stone house bridge",
    "river stone tower bridge",
    "river stone house bridge tower",
    "stone house bridge",
]


@pytest.fixture()
def lines() -> tuple[list[LineRecord], list[LineRecord]]:
    """The true lines (what the images show) and the dataset records with the given transcriptions: a
    clean line, a wrong inner word, a word the image lacks at the end and a word missing at the end."""
    truth = [render_line(text, f"line-{n}", height=48) for n, text in enumerate(TRUE)]
    given = [
        dataclasses.replace(r, text=text, alignment=None, split="train")
        for r, text in zip(truth, GIVEN, strict=True)
    ]
    return truth, given


def _dataset(path: Path, records: list[LineRecord]) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png")
    prepared = [(record_metadata(r), encode_image(r.image, "png")) for r in records]
    write_units([("page", prepared, {"written": len(prepared)})], writer)
    writer.close({})
    return LineDataset(path)


def test_screening_finds_corrupted_transcriptions(lines: tuple[list[LineRecord], list[LineRecord]]) -> None:
    truth, given = lines
    frames = OracleFrames(truth, "".join(sorted({c for t in TRUE + GIVEN for c in t})))
    aligner = CtcAligner(frames.characters, frames.normalization, frames.line_height, "oracle")
    batch = model_input(LineCollator(frames.line_height)(given), "cpu")
    results = [line.screening for line in aligner.align(frames(batch), batch.texts, batch.placements)]
    assert all(s is not None for s in results)
    verdicts = [(s.verdict, s.reason) for s in results]  # type: ignore[union-attr]
    assert verdicts == [
        (Verdict.KEEP, None),
        (Verdict.DROP, DropReason.INNER_ERROR),
        (Verdict.TRIM, None),
        (Verdict.TRIM, None),
    ]
    # The kept text excludes "tower" (and may lose "bridge", onto which the path squeezes part of it).
    start, end = results[2].text_range  # type: ignore[union-attr, misc]
    assert start == 0 and len("river stone house") <= end <= len("river stone house bridge")
    # The text is complete; the crop ends between "bridge" and "river", placed by the true alignment.
    spans = truth[3].alignment.spans  # type: ignore[union-attr]
    x_end = results[3].x_range[1]  # type: ignore[union-attr, index]
    assert results[3].text_range == (0, len("stone house bridge"))  # type: ignore[union-attr]
    assert max(s.x_end for s in spans if s.text_end <= len("stone house bridge")) - 1 <= x_end
    assert x_end <= min(s.x_start for s in spans if s.text_start >= len("stone house bridge ")) + 1


def test_export_drops_trims_and_copies(
    tmp_path: Path,
    lines: tuple[list[LineRecord], list[LineRecord]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    truth, given = lines
    # A test line with a wrong word: test splits are not screened, so it is copied.
    tested = dataclasses.replace(given[1], line_id="line-4", split="test")
    dataset = _dataset(tmp_path / "data", [*given, tested])
    frames = OracleFrames(
        [*truth, dataclasses.replace(truth[1], line_id="line-4")],
        "".join(sorted({c for t in TRUE + GIVEN for c in t})),
    )
    summary = align_dataset(dataset, frames, tmp_path / "set", np.arange(len(given) + 1))
    assert summary["screen_verdicts"] == {"drop": 2, "keep": 1, "trim": 2}
    code = main(
        ["data", "screen-export", str(tmp_path / "data"), "--alignments", str(tmp_path / "set"),
         "--output", str(tmp_path / "screened")]
    )  # fmt: skip
    assert code == 0
    counts = json.loads(capsys.readouterr().out)["counts"]
    assert counts == {"drop": 1, "drop:inner_error": 1, "keep": 1, "other_split": 1, "trim": 2}
    screened = LineDataset(tmp_path / "screened")
    assert [screened[i].line_id for i in range(len(screened))] == ["line-0", "line-2", "line-3", "line-4"]
    assert screened.raw(3) == dataset.raw(4)
    # The source settings stay, so that training still checks the crop geometry.
    assert screened.meta["settings"]["source_settings"] == dataset.meta["settings"]
    assert screened.raw(0) == dataset.raw(0)  # kept lines are copied unchanged
    trimmed = screened[1]
    assert trimmed.text.startswith("river stone house") and "tower" not in trimmed.text
    assert trimmed.margins[1] == 0 and trimmed.alignment is None
    assert trimmed.width < given[2].width
    assert screened[2].text == "stone house bridge" and screened[2].width < given[3].width
    assert screened.meta["screening"]["counts"]["trim"] == 2
    with pytest.raises(FileExistsError):
        export_screened(dataset, AlignmentSet(tmp_path / "set"), tmp_path / "screened")
    # An alignment set made without screening is refused instead of exporting an unscreened copy.
    alignments = AlignmentSet(tmp_path / "set")
    alignments.meta["settings"].pop("screen")
    with pytest.raises(ValueError, match="no screening"):
        export_screened(dataset, alignments, tmp_path / "other")
