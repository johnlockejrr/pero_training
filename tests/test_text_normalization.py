import random
import unicodedata

import pytest

from pero_training.text import NormalizationPolicy, NormalizedText

NFC = NormalizationPolicy.NFC

CASES = [
    "",
    "Příliš žluťoučký kůň",  # precomposed Czech
    "Pr\u030ci\u0301lis\u030c",  # decomposed Czech
    "e\u0301",  # many-to-one
    "\u0344",  # one-to-many (combining greek dialytika tonos -> two marks)
    "q\u0307\u0323",  # canonical reordering of marks
    "a\u0328\u0301",  # partial composition: ą + acute
    "\u1100\u1161\u11a8",  # Hangul jamo composing across starters
    "\u0b47\u0b3e",  # composing starter (Oriya)
    "\ufb01 ff",  # ligature (unchanged by NFC)
    "  two  spaces\tand\ttabs ",
    "\U00101010x\ufffd",  # private use and replacement character
    "w\u030a v\u0303 e\u0364",  # combinations present in PERO vocabularies
]


@pytest.mark.parametrize("raw", CASES)
def test_groups_reconstruct_both_texts(raw: str) -> None:
    normalized = NormalizedText.from_raw(raw, NFC)
    assert normalized.text == unicodedata.normalize("NFC", raw)
    groups = zip(normalized.raw_starts, normalized.raw_starts[1:], strict=False)
    norm_groups = zip(normalized.norm_starts, normalized.norm_starts[1:], strict=False)
    for (r0, r1), (n0, n1) in zip(groups, norm_groups, strict=True):
        assert unicodedata.normalize("NFC", raw[r0:r1]) == normalized.text[n0:n1]


@pytest.mark.parametrize("raw", CASES)
def test_group_boundaries_are_safe_cut_points(raw: str) -> None:
    normalized = NormalizedText.from_raw(raw, NFC)
    for offset in normalized.raw_starts:
        assert normalized.is_raw_boundary(offset)
        joined = unicodedata.normalize("NFC", raw[:offset]) + unicodedata.normalize("NFC", raw[offset:])
        assert joined == normalized.text


def test_many_to_one_spans_expand_to_the_group() -> None:
    normalized = NormalizedText.from_raw("xe\u0301y", NFC)
    assert normalized.text == "x\u00e9y"
    assert normalized.to_raw_span(1, 2) == (1, 3)
    assert normalized.to_normalized_span(2, 3) == (1, 2)  # the mark alone maps to its whole group
    assert not normalized.is_raw_boundary(2)
    assert normalized.to_normalized_span(0, 4) == (0, 3)


def test_one_to_many() -> None:
    normalized = NormalizedText.from_raw(
        "b\u0344c", NFC
    )  # U+0344 becomes two marks; b̈ has no precomposed form
    assert normalized.text == "b\u0308\u0301c"
    assert normalized.to_raw_span(1, 2) == (0, 2)  # 'b' + marks form one group
    assert normalized.to_normalized_span(2, 3) == (3, 4)


def test_empty_spans() -> None:
    normalized = NormalizedText.from_raw("ae\u0301", NFC)
    assert normalized.to_raw_span(1, 1) == (1, 1)
    assert normalized.to_normalized_span(2, 2) == (2, 2)  # inside a group: moves to the group end
    with pytest.raises(ValueError):
        normalized.to_raw_span(0, 9)


def test_identity_keeps_everything() -> None:
    raw = "e\u0301 x"
    normalized = NormalizedText.from_raw(raw, NormalizationPolicy.IDENTITY)
    assert normalized.text == raw
    assert normalized.to_raw_span(1, 2) == (1, 2)


def test_random_strings_roundtrip() -> None:
    alphabet = "aeiouczrsAE \u0301\u030c\u0308\u0323\u0307\u0328\u0344\u1100\u1161\u11a8\u0b47\u0b3e"
    rng = random.Random(0)
    for _ in range(2000):
        raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        normalized = NormalizedText.from_raw(raw, NFC)
        assert normalized.text == unicodedata.normalize("NFC", raw)
        for start in range(len(normalized.text)):
            raw_start, raw_end = normalized.to_raw_span(start, start + 1)
            back = normalized.to_normalized_span(raw_start, raw_end)
            assert back[0] <= start < back[1]
