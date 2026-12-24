import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.cli import main
from pero_training.config import CropConfig
from pero_training.data.directory import DirectoryDatasetWriter, image_path, read_directory_dataset
from pero_training.data.lmdb import LineDataset
from pero_training.prepare.pipeline import (
    Grouping,
    PreparationError,
    SplitSpec,
    find_page_image,
    page_numbers,
    prepare_line_lists,
    prepare_page_xml,
    total_stats,
)
from pero_training.testing.pages import write_page

TEXTS = ["Brno river 1848", "request account name", "town list a v na"]


@pytest.fixture
def pages(tmp_path: Path) -> Path:
    root = tmp_path / "pages"
    write_page(root, "doc1-p1", TEXTS, radius=600.0, words=True)
    write_page(root, "doc1-p2", TEXTS[:2])
    write_page(root, "doc2-p1", TEXTS[1:])
    # A page whose image is missing.
    write_page(root, "doc3-p1", TEXTS[:1])
    (root / "doc3-p1.png").unlink()
    # A page with problematic lines: no text, empty text, no baseline.
    xml = (root / "doc2-p1.xml").read_text(encoding="utf-8")
    xml = xml.replace("<TextEquiv><Unicode>town list a v na</Unicode></TextEquiv>", "")
    xml = xml.replace(
        '<TextLine id="l001"',
        '<TextLine id="l009"><TextEquiv><Unicode> </Unicode></TextEquiv>'
        '</TextLine><TextLine id="l010"><TextEquiv><Unicode>x</Unicode></TextEquiv></TextLine>'
        '<TextLine id="l001"',
    )
    (root / "doc2-p1.xml").write_text(xml, encoding="utf-8")
    (root / "broken.xml").write_text("<PcGts", encoding="utf-8")
    return root


GROUPING = Grouping(
    source="synthetic", document_pattern=r"^(doc\d+)-", split=SplitSpec.parse("train=0.5,test=0.5")
)


def prepare(pages: Path, output: Path, workers: int = 0, resume: bool = False) -> dict[str, object]:
    writer = DirectoryDatasetWriter(output, "png", resume=resume, settings={"test": 1})
    summary = prepare_page_xml([str(pages)], writer, CropConfig(), GROUPING, workers=workers)
    writer.close({"totals": total_stats(writer.unit_stats())})
    return summary


def test_page_preparation_reports_every_problem(pages: Path, tmp_path: Path) -> None:
    summary = prepare(pages, tmp_path / "out")
    assert summary["written"] == 3 + 2 + 1
    assert summary["skipped"] == {
        "bad_page_xml": 1,
        "missing_image": 1,
        "missing_image_lines": 1,
        "no_text": 1,
        "empty_text": 1,
        "no_baseline": 1,
    }

    records = list(read_directory_dataset(tmp_path / "out"))
    assert len(records) == 6
    first = records[0]
    assert first.line_id == "doc1-p1/l001" and first.page_id == "doc1-p1" and first.document_id == "doc1"
    assert first.reading_order == 0 and first.source == "synthetic" and first.height == 48
    assert first.region_id == "r1"
    assert sorted({(r.page_id, r.page_number) for r in records}) == [
        ("doc1-p1", 0),
        ("doc1-p2", 1),
        ("doc2-p1", 0),
    ]
    assert first.geometry is not None and first.geometry.cropper == "curved-arc@1"
    assert first.alignment is not None  # from PAGE words
    # Splits are per document.
    by_document: dict[str, set[str | None]] = {}
    for record in records:
        assert record.document_id is not None
        by_document.setdefault(record.document_id, set()).add(record.split)
    assert all(len(splits) == 1 for splits in by_document.values())


def test_output_is_independent_of_workers(pages: Path, tmp_path: Path) -> None:
    prepare(pages, tmp_path / "serial")
    prepare(pages, tmp_path / "parallel", workers=2)
    assert (tmp_path / "serial" / "manifest.jsonl").read_bytes() == (
        tmp_path / "parallel" / "manifest.jsonl"
    ).read_bytes()
    first = sorted(
        p.relative_to(tmp_path / "serial") for p in (tmp_path / "serial" / "images").rglob("*.png")
    )
    for relative in first:
        assert (tmp_path / "serial" / relative).read_bytes() == (
            tmp_path / "parallel" / relative
        ).read_bytes()


def test_resume_after_interruption(pages: Path, tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    prepare(pages, reference)
    interrupted = tmp_path / "interrupted"
    writer = DirectoryDatasetWriter(interrupted, "png", settings={"test": 1})
    prepare_page_xml([str(pages / "doc1-p1.xml")], writer, CropConfig(), GROUPING)
    # Simulate a crash in the middle of the next page: records written, unit not marked completed.
    with (interrupted / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps({"unit": "doc1-p2", "line_id": "partial"}) + "\n")
    summary = prepare(pages, interrupted, resume=True)
    assert summary["resumed_pages"] == 1
    assert (interrupted / "manifest.jsonl").read_bytes() == (reference / "manifest.jsonl").read_bytes()
    assert json.loads((interrupted / "dataset.json").read_text())["totals"]["written"] == 6


def test_resume_refuses_changed_settings(tmp_path: Path) -> None:
    DirectoryDatasetWriter(tmp_path / "out", "png", settings={"split": "a"})
    with pytest.raises(FileExistsError, match=r"settings differ.*split"):
        DirectoryDatasetWriter(tmp_path / "out", "png", resume=True, settings={"split": "b"})
    with pytest.raises(FileExistsError, match="not empty"):
        DirectoryDatasetWriter(tmp_path / "out", "png", settings={"split": "a"})


def test_split_spec() -> None:
    spec = SplitSpec.parse("train=0.8,val=0.1,test=0.1")
    assignments = [spec.assign(f"doc{i}") for i in range(2000)]
    assert assignments == [spec.assign(f"doc{i}") for i in range(2000)]
    assert 0.75 < assignments.count("train") / 2000 < 0.85
    for bad in ["train=0.5", "train", "train=x,test=1", "=1"]:
        with pytest.raises(PreparationError):
            SplitSpec.parse(bad)


def test_document_pattern_must_match() -> None:
    with pytest.raises(PreparationError, match="does not match"):
        Grouping(document_pattern=r"^doc(\d+)").document_of("page7")


def test_page_numbers_follow_natural_order_within_documents() -> None:
    pages = ["b-p10", "a-p2", "b-p9", "a-p10", "a-p1", "other"]
    numbers = page_numbers(pages, Grouping(document_pattern=r"^(\w)-"))
    assert numbers == {"a-p1": 0, "a-p2": 1, "a-p10": 2, "b-p9": 0, "b-p10": 1}
    assert page_numbers(pages, Grouping()) == dict.fromkeys(pages, 0)  # one page per document


def test_find_page_image(tmp_path: Path) -> None:
    write_page(tmp_path, "Book-0001", ["a"])
    (tmp_path / "Book-0001.png").rename(tmp_path / "Book-0001.PNG")
    from pero_training.prepare.page_xml import parse_page_xml

    page = parse_page_xml(tmp_path / "Book-0001.xml")
    object.__setattr__(page, "image_filename", "0001")  # e.g. a bare scan number, as in some exports
    found = find_page_image(tmp_path / "Book-0001.xml", page, None)
    assert found is not None and found.name.lower() == "book-0001.png"


def test_duplicate_page_ids_are_refused(pages: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(pages / "doc1-p1.xml", other / "doc1-p1.xml")
    writer = DirectoryDatasetWriter(tmp_path / "out", "png")
    with pytest.raises(PreparationError, match="unique"):
        prepare_page_xml([str(pages), str(other)], writer, CropConfig(), Grouping())


def test_line_list_import(tmp_path: Path) -> None:
    images = tmp_path / "lines"
    images.mkdir()
    for name in ["a-1", "a-2", "b-1"]:
        cv2.imwrite(str(images / f"{name}.png"), np.full((32, 50, 3), 200, dtype=np.uint8))
    (images / "broken.png").write_bytes(b"not an image")
    listing = tmp_path / "list.txt"
    listing.write_text("a-1.png first line\na-2.png  two  spaces\nb-1.png\nbroken.png x\n", encoding="utf-8")
    writer = DirectoryDatasetWriter(tmp_path / "out", "png")
    grouping = Grouping(document_pattern=r"^(\w)-")
    summary = prepare_line_lists([str(listing)], images, writer, grouping, chunk_size=2)
    writer.close({})
    assert summary["units"] == 2 and summary["written"] == 2
    assert summary["skipped"] == {"empty_text": 1, "unreadable_image": 1}
    records = list(read_directory_dataset(tmp_path / "out"))
    assert [(r.line_id, r.document_id, r.text) for r in records] == [
        ("a-1", "a", "first line"),
        ("a-2", "a", " two  spaces"),
    ]
    assert records[0].geometry is None
    # PNG input in a PNG dataset is copied byte for byte.
    assert (tmp_path / "out" / image_path("a-1", "png")).read_bytes() == (images / "a-1.png").read_bytes()


def test_cli_prepare_page_xml(pages: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (pages / "broken.xml").unlink()
    output = tmp_path / "cli"
    arguments = [
        "prepare",
        "page-xml",
        str(pages),
        "--output",
        str(output),
        "--split",
        "train=1",
        "-o",
        "crop.height=40",
    ]
    assert main(arguments) == 0
    totals = json.loads(capsys.readouterr().out)
    assert totals["written"] == 6
    meta = json.loads((output / "dataset.json").read_text())
    assert meta["settings"]["crop"]["height"] == 40
    dataset = LineDataset(output)  # sharded LMDB is the default format
    assert {dataset[i].height for i in range(len(dataset))} == {40}
    assert set(dataset.index["height"]) == {40}
    assert main(arguments) == 2  # the output exists and is finished
    assert "already contains" in capsys.readouterr().err

    low = tmp_path / "low"
    assert main([*arguments[:4], str(low), *arguments[5:], "--jpeg-quality", "30"]) == 0
    assert json.loads((low / "dataset.json").read_text())["settings"]["jpeg_quality"] == 30
    low_bytes = sum(len(LineDataset(low).raw(i)[1]) for i in range(6))
    assert low_bytes < sum(len(dataset.raw(i)[1]) for i in range(6))

    wide = tmp_path / "wide"
    margins = ["-o", "crop.margin_vertical=0.25", "-o", "crop.margin_horizontal=0.125"]
    assert main([*arguments[:4], str(wide), *arguments[5:], *margins]) == 0
    capsys.readouterr()
    wide_dataset = LineDataset(wide)
    for i in range(6):
        plain, record = dataset[i], wide_dataset[i]
        assert record.margins == (10, 5) and record.height == 60
        assert record.geometry is not None and record.geometry.transform["margin_rows"] == 10
        assert record.plain_image().shape == plain.image.shape
        assert np.abs(record.plain_image().astype(int) - plain.image.astype(int)).mean() < 2  # JPEG
    assert set(wide_dataset.index["height"]) == {40} and set(wide_dataset.index["margin_rows"]) == {10}
    assert wide_dataset.index["width"].tolist() == dataset.index["width"].tolist()
    assert main(["data", "stats", str(wide), "--validate"]) == 0
    assert json.loads(capsys.readouterr().out)["validation"]["problems"] == 0


def test_parallel_execution_is_bounded(tmp_path: Path) -> None:
    from pero_training.prepare.pipeline import LineChunkTask, _run, process_line_chunk

    drawn = []

    def tasks():  # type: ignore[no-untyped-def]
        for index in range(50):
            drawn.append(index)
            yield LineChunkTask(f"u{index}", (), tmp_path, Grouping(), "png", False)

    results = _run(process_line_chunk, tasks(), workers=2)
    first = next(results)
    assert first.unit == "u0"
    assert len(drawn) <= 2 * 2 + 1  # never more than 2 * workers tasks in flight
    assert [r.unit for r in results] == [f"u{i}" for i in range(1, 50)]


def test_equal_list_names_get_distinct_units(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ["a", "b"]:
        cv2.imwrite(str(images / f"{name}.png"), np.full((8, 8, 3), 100, dtype=np.uint8))
    for directory, name in [("one", "a"), ("two", "b")]:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "lines.all").write_text(f"{name}.png text\n", encoding="utf-8")
    writer = DirectoryDatasetWriter(tmp_path / "out", "png")
    lists = [str(tmp_path / "one" / "lines.all"), str(tmp_path / "two" / "lines.all")]
    summary = prepare_line_lists(lists, images, writer, Grouping())
    assert summary["units"] == 2 and summary["written"] == 2
    assert writer.completed_units() == {"0:lines.all:0", "1:lines.all:0"}
