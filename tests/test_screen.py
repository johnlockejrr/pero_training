"""CTC screening of transcriptions (pero_training.alignment.screen) and the screened export."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from pero_training.alignment.ctc import CtcAligner
from pero_training.alignment.export import export_screened
from pero_training.alignment.run import align_dataset
from pero_training.alignment.screen import DropReason, ScreenSettings, Verdict, screen_line
from pero_training.augment import model_input
from pero_training.cli import ScreenDefaults, main
from pero_training.contracts import LineRecord
from pero_training.data.alignments import AlignmentSet
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.records import encode_image, record_metadata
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
    text: str = TEXT, bad: str = "", extra: tuple[int, ...] = ()
) -> tuple[str, str | None, object, object]:
    """Screen ``text`` with the units at the positions in ``bad`` wrong and the model reading characters
    the reference lacks at the frames ``extra``."""
    regret = np.zeros(FRAMES)
    reads = np.full(FRAMES, -1)
    emissions, spaces, ranges = [], [], []
    for i, c in enumerate(text):
        frame = unit_frame(i)
        emissions.append((frame, frame + 1))
        spaces.append(c == " ")
        ranges.append((i, i + 1))
        if c != " ":
            reads[frame] = ord(c)
    for i in (i for i, c in enumerate(bad) if c == "x"):
        regret[unit_frame(i)] = 9.0
    for frame in extra:
        regret[frame] = 9.0
        reads[frame] = 1
    result = screen_line(regret, reads, emissions, spaces, ranges, lambda f: 10.0 * f, 600.0, SETTINGS)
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
    given = [dataclasses.replace(r, text=text, alignment=None) for r, text in zip(truth, GIVEN, strict=True)]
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
    dataset = _dataset(tmp_path / "data", given)
    frames = OracleFrames(truth, "".join(sorted({c for t in TRUE + GIVEN for c in t})))
    summary = align_dataset(dataset, frames, tmp_path / "set", np.arange(len(given)))
    assert summary["screen_verdicts"] == {"drop": 1, "keep": 1, "trim": 2}
    code = main(
        ["data", "screen-export", str(tmp_path / "data"), "--alignments", str(tmp_path / "set"),
         "--output", str(tmp_path / "screened")]
    )  # fmt: skip
    assert code == 0
    counts = json.loads(capsys.readouterr().out)["counts"]
    assert counts == {"drop": 1, "drop:inner_error": 1, "keep": 1, "trim": 2}
    screened = LineDataset(tmp_path / "screened")
    assert [screened[i].line_id for i in range(len(screened))] == ["line-0", "line-2", "line-3"]
    assert screened.raw(0) == dataset.raw(0)  # kept lines are copied unchanged
    trimmed = screened[1]
    assert trimmed.text.startswith("river stone house") and "tower" not in trimmed.text
    assert trimmed.margins[1] == 0 and trimmed.alignment is None
    assert trimmed.width < given[2].width
    assert screened[2].text == "stone house bridge" and screened[2].width < given[3].width
    assert screened.meta["screening"]["counts"]["trim"] == 2
    with pytest.raises(FileExistsError):
        export_screened(dataset, AlignmentSet(tmp_path / "set"), tmp_path / "screened")
