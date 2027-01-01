from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.config import CropConfig
from pero_training.data.directory import DirectoryDatasetWriter, read_directory_dataset
from pero_training.prepare.page_xml import PageXmlError, parse_page_xml
from pero_training.prepare.pipeline import Grouping, SplitSpec, prepare_page_xml, total_stats

ALTO = """<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Description><MeasurementUnit>{unit}</MeasurementUnit>
    <sourceImageInformation><fileName>page.png</fileName></sourceImageInformation></Description>
  <Layout><Page WIDTH="400" HEIGHT="200" ID="p"><PrintSpace>
    <TextBlock ID="b1">
      <TextLine ID="l1" BASELINE="20 60 380 64" HPOS="20" VPOS="30" WIDTH="360" HEIGHT="40">
        <Shape><Polygon POINTS="20 30 380 30 380 72 20 70"/></Shape>
        <String CONTENT="Hello" HPOS="20" VPOS="30" WIDTH="100" HEIGHT="40"/><SP/>
        <String CONTENT="wor"/><HYP CONTENT="-"/>
      </TextLine>
    </TextBlock>
    <TextBlock ID="b2">
      <TextLine ID="l2" BASELINE="150" HPOS="30" VPOS="120" WIDTH="300" HEIGHT="40">
        <String CONTENT="two"/><String CONTENT="words"/>
      </TextLine>
      <TextLine ID="l3" HPOS="30" VPOS="170" WIDTH="300" HEIGHT="20"/>
    </TextBlock>
  </PrintSpace></Page></Layout>
</alto>"""


def test_alto_lines_are_read() -> None:
    page = parse_page_xml(ALTO.format(unit="pixel").encode())
    assert (page.image_filename, page.width, page.height) == ("page.png", 400, 200)
    first, second, third = page.lines
    assert (first.line_id, first.region_id, first.reading_order) == ("l1", "b1", 0)
    assert first.text == "Hello wor-" and first.heights is None and first.words == ()
    assert first.baseline is not None and first.baseline.tolist() == [[20, 60], [380, 64]]
    assert first.polygon is not None and len(first.polygon) == 4
    # A single BASELINE value spans the line box; without a Shape, the box is the polygon.
    assert second.text == "two words" and second.region_id == "b2"
    assert second.baseline is not None and second.baseline.tolist() == [[30, 150], [330, 150]]
    assert second.polygon is not None and second.polygon.tolist()[2] == [330, 160]
    assert third.text is None and third.baseline is None


def test_alto_units_other_than_pixels_are_refused() -> None:
    with pytest.raises(PageXmlError, match="MeasurementUnit"):
        parse_page_xml(ALTO.format(unit="mm10").encode())
    assert len(parse_page_xml(ALTO.format(unit="").encode()).lines) == 3  # missing: pixels


def test_alto_page_size_is_optional_and_one_page_only() -> None:
    base = ALTO.format(unit="pixel")
    page = parse_page_xml(base.replace(' WIDTH="400" HEIGHT="200"', "").encode())
    assert (page.width, page.height, len(page.lines)) == (0, 0, 3)
    with pytest.raises(PageXmlError, match="WIDTH"):
        parse_page_xml(base.replace('WIDTH="400"', 'WIDTH="wide"').encode())
    two = base.replace("</Page></Layout>", '</Page><Page WIDTH="1" HEIGHT="1" ID="q"/></Layout>')
    with pytest.raises(PageXmlError, match="2 ALTO Page"):
        parse_page_xml(two.encode())


def test_alto_soft_hyphen_becomes_a_hyphen() -> None:
    text = ALTO.format(unit="pixel").replace('HYP CONTENT="-"', 'HYP CONTENT="\u00ad"')
    page = parse_page_xml(text.encode())
    assert page.lines[0].text == "Hello wor-"


def test_alto_pages_are_prepared(tmp_path: Path) -> None:
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "p1.xml").write_text(ALTO.format(unit="pixel"), encoding="utf-8")
    image = np.full((200, 400, 3), 230, np.uint8)
    cv2.putText(image, "Hello wor-", (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.imwrite(str(pages / "page.png"), image)
    writer = DirectoryDatasetWriter(tmp_path / "out", "png", resume=False, settings={})
    grouping = Grouping(source="alto", document_pattern=None, split=SplitSpec.parse("train=1.0"))
    summary = prepare_page_xml([str(pages)], writer, CropConfig(), grouping, workers=0)
    writer.close({"totals": total_stats(writer.unit_stats())})
    records = read_directory_dataset(tmp_path / "out")
    assert [r.text for r in records] == ["Hello wor-", "two words"]
    assert summary["notes"] == {"heights_estimated": 2}
