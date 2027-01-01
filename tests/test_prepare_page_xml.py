import numpy as np
import pytest

from pero_training.prepare.page_xml import PageXmlError, parse_page_xml

PAGE_2013 = b"""<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Page imageFilename="scan 01.jpg" imageWidth="1000" imageHeight="800">
    <ReadingOrder><OrderedGroup id="g">
      <RegionRefIndexed index="0" regionRef="r2"/>
      <RegionRefIndexed index="1" regionRef="r1"/>
    </OrderedGroup></ReadingOrder>
    <TextRegion id="r1">
      <TextLine id="r1-l1" custom="readingOrder {index:0;} heights_v2:[20.5,8]">
        <Coords points="10,10 200,10 200,40 10,40"/>
        <Baseline points="10,30 200,30"/>
        <Word id="w1"><Coords points="10,10 60,10 60,40 10,40"/>
          <TextEquiv><Unicode>Ahoj</Unicode></TextEquiv></Word>
        <TextEquiv conf="0.9"><Unicode>Ahoj &amp; svete</Unicode></TextEquiv>
      </TextLine>
      <TextLine id="r1-l2">
        <Coords points="10,50 200,50 200,80"/>
        <TextEquiv><Unicode></Unicode></TextEquiv>
      </TextLine>
      <TextRegion id="r1-nested">
        <TextLine id="n-l1"><Baseline points="1,2 x,4"/></TextLine>
      </TextRegion>
    </TextRegion>
    <TextRegion id="r2">
      <TextLine id="r2-l1" custom="heights_v2:[0,5]"><Baseline points="5,5 50,6"/></TextLine>
    </TextRegion>
  </Page>
</PcGts>
"""


def test_parse_lines_in_reading_order() -> None:
    page = parse_page_xml(PAGE_2013)
    assert (page.image_filename, page.width, page.height) == ("scan 01.jpg", 1000, 800)
    assert [line.line_id for line in page.lines] == ["r2-l1", "r1-l1", "r1-l2", "n-l1"]
    assert [line.reading_order for line in page.lines] == [0, 1, 2, 3]
    first = page.lines[1]
    assert first.region_id == "r1"
    assert first.text == "Ahoj & svete"
    assert first.heights == (20.5, 8.0)
    assert first.baseline is not None and np.array_equal(first.baseline, [[10, 30], [200, 30]])
    assert [w.text for w in first.words] == ["Ahoj"]


def test_problems_are_reported_per_line() -> None:
    page = parse_page_xml(PAGE_2013)
    by_id = {line.line_id: line for line in page.lines}
    assert by_id["r1-l2"].baseline is None and by_id["r1-l2"].text == ""
    assert by_id["n-l1"].baseline is None  # malformed points
    assert by_id["n-l1"].text is None
    assert by_id["r2-l1"].heights is None  # non-positive heights are not used


def test_page_2010_point_elements() -> None:
    xml = b"""<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2010-03-19"><Page
      imageFilename="a.png" imageWidth="10" imageHeight="10"><TextRegion id="r"><TextLine id="l">
      <Baseline><Point x="1" y="2"/><Point x="8" y="2"/></Baseline></TextLine></TextRegion></Page></PcGts>"""
    line = parse_page_xml(xml).lines[0]
    assert line.baseline is not None and line.baseline.tolist() == [[1, 2], [8, 2]]


@pytest.mark.parametrize("data", [b"<not xml", b"<PcGts/>", b'<PcGts><Page imageWidth="x"/></PcGts>'])
def test_invalid_documents(data: bytes) -> None:
    with pytest.raises(PageXmlError):
        parse_page_xml(data)


def page_with_reading_order(order: str, regions: str = "A B C D E") -> bytes:
    region_xml = "".join(
        f'<TextRegion id="{r}"><TextLine id="{r}1"><Baseline points="0,0 9,0"/></TextLine></TextRegion>'
        for r in regions.split()
    )
    return (
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
        '<Page imageFilename="a"'
        f' imageWidth="10" imageHeight="10"><ReadingOrder>{order}</ReadingOrder>{region_xml}</Page></PcGts>'
    ).encode()


def regions_in_order(data: bytes) -> list[str]:
    return [line.region_id for line in parse_page_xml(data).lines]


def test_nested_ordered_groups_keep_local_indices() -> None:
    order = """<OrderedGroup id="root">
      <OrderedGroupIndexed id="g2" index="1">
        <RegionRefIndexed index="1" regionRef="D"/><RegionRefIndexed index="0" regionRef="C"/>
      </OrderedGroupIndexed>
      <OrderedGroupIndexed id="g1" index="0">
        <RegionRefIndexed index="0" regionRef="A"/><RegionRefIndexed index="1" regionRef="B"/>
      </OrderedGroupIndexed>
    </OrderedGroup>"""
    assert regions_in_order(page_with_reading_order(order)) == ["A", "B", "C", "D", "E"]


def test_unordered_groups_and_group_region_refs() -> None:
    order = """<OrderedGroup id="root">
      <UnorderedGroupIndexed id="u" index="1"><RegionRef regionRef="E"/><RegionRef regionRef="C"/>
      </UnorderedGroupIndexed>
      <OrderedGroupIndexed id="t" index="0" regionRef="B"><RegionRefIndexed index="0" regionRef="D"/>
      </OrderedGroupIndexed>
    </OrderedGroup>"""
    # The table region B precedes its members; the unordered group keeps document order; A is unlisted.
    assert regions_in_order(page_with_reading_order(order)) == ["B", "D", "E", "C", "A"]


def test_heights_in_the_json_custom_of_newer_pero_versions() -> None:
    xml = b"""<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
      <Page imageFilename="p.jpg" imageWidth="100" imageHeight="50"><TextRegion id="r">
        <TextLine id="l" custom="{&quot;heights&quot;: [12.5, 4.0]}"><Baseline points="5,30 90,31"/>
          <TextEquiv><Unicode>x</Unicode></TextEquiv></TextLine>
      </TextRegion></Page></PcGts>"""
    assert parse_page_xml(xml).lines[0].heights == (12.5, 4.0)
