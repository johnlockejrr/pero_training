import json
import os
from pathlib import Path

import pytest

from pero_training.config import TextConfig
from pero_training.text import (
    CharTokenizer,
    LayoutKind,
    NormalizationPolicy,
    TokenizationError,
    UnknownPolicy,
    Vocabulary,
    VocabularyError,
)
from pero_training.text.tokenizer import tokenizer_from_config

TEXTS = ["Příliš žluťoučký kůň", "úpěl ďábelské ódy", "Pr\u030ci\u0301lis\u030c 1848", "ﬁ ligature"]


class TestVocabulary:
    def test_build_is_deterministic_and_normalized(self) -> None:
        first = Vocabulary.build(TEXTS)
        assert first == Vocabulary.build(reversed(TEXTS))
        assert list(first.symbols) == sorted(first.symbols)
        assert "\u030c" not in first  # decomposed input contributes composed symbols
        assert "ř" in first and "ﬁ" in first and " " in first

    def test_min_count_and_extra_symbols(self) -> None:
        vocabulary = Vocabulary.build(["aab"], min_count=2, extra_symbols=["\ufffd"])
        assert vocabulary.symbols == ("a", "\ufffd")

    def test_rejects_invalid_symbols(self) -> None:
        with pytest.raises(VocabularyError, match="single code points"):
            Vocabulary(["ab"])
        with pytest.raises(VocabularyError, match="duplicate"):
            Vocabulary(["a", "a"])

    def test_pero_engine_order_is_kept(self, tmp_path: Path) -> None:
        characters = ["\ufffd", " ", "b", "a", "\u0364", "\U00101010"]
        path = tmp_path / "ocr_engine.json"
        path.write_text(json.dumps({"characters": characters, "line_px_height": 48}), encoding="utf-8")
        assert Vocabulary.from_pero_engine(path).symbols == tuple(characters)
        path.write_text("{}", encoding="utf-8")
        with pytest.raises(VocabularyError, match="characters"):
            Vocabulary.from_pero_engine(path)

    def test_report_normalization(self) -> None:
        assert Vocabulary(["a", "\u212b"]).report_normalization(NormalizationPolicy.NFC) == {"\u212b": "Å"}


class TestTokenizer:
    def tokenizer(self, layout: LayoutKind = LayoutKind.CTC, **kwargs: object) -> CharTokenizer:
        return CharTokenizer(Vocabulary.build([*TEXTS, "\ufffd"]), layout, **kwargs)  # type: ignore[arg-type]

    @pytest.mark.parametrize("raw", TEXTS)
    def test_roundtrip_returns_normalized_text(self, raw: str) -> None:
        tokenizer = self.tokenizer()
        encoding = tokenizer.encode(raw)
        assert tokenizer.decode(encoding.ids) == encoding.normalized.text

    def test_raw_spans_of_decomposed_text(self) -> None:
        raw = "Pr\u030ci\u0301"
        encoding = self.tokenizer().encode(raw)
        assert encoding.normalized.text == "Pří"
        assert encoding.raw_spans == ((0, 1), (1, 3), (3, 5))

    def test_layouts(self) -> None:
        ctc = self.tokenizer(LayoutKind.CTC)
        n = len(ctc.vocabulary)
        assert (ctc.layout.blank, ctc.layout.size) == (n, n + 1)
        ar = self.tokenizer(LayoutKind.AUTOREGRESSIVE)
        assert (ar.layout.bos, ar.layout.eos, ar.layout.pad, ar.layout.size) == (n, n, n + 1, n + 2)
        assert all(ar.layout.is_text(t) for t in ar.encode("kůň").ids)
        with pytest.raises(TokenizationError, match="not a text token"):
            ar.decode([0, n])
        with pytest.raises(TokenizationError):
            ar.decode([-1])

    def test_unknown_policies(self) -> None:
        with pytest.raises(TokenizationError, match=r"U\+0058 LATIN CAPITAL LETTER X.*offset 2"):
            self.tokenizer().encode("abX")
        replacing = self.tokenizer(unknown=UnknownPolicy.REPLACE)
        ids = replacing.encode("abX").ids
        assert replacing.decode(ids) == "ab\ufffd"
        assert replacing.unknown_symbols("abXY") == {"X", "Y"}
        with pytest.raises(TokenizationError, match=r"needs U\+0021"):
            self.tokenizer(unknown=UnknownPolicy.REPLACE, unknown_symbol="!")

    def test_encode_ids_equals_encode(self) -> None:
        tokenizer = self.tokenizer()
        for raw in [*TEXTS, "", "Pr\u030ci\u0301"]:
            assert tokenizer.encode_ids(raw) == tokenizer.encode(raw).ids
        with pytest.raises(TokenizationError, match=r"U\+0058 LATIN CAPITAL LETTER X.*offset 2"):
            tokenizer.encode_ids("abX")
        replacing = self.tokenizer(unknown=UnknownPolicy.REPLACE)
        assert replacing.encode_ids("abXY") == replacing.encode("abXY").ids
        assert tokenizer.targets(["kůň", ""]).lengths.tolist() == [3, 0]

    def test_rejects_vocabulary_inconsistent_with_normalization(self) -> None:
        with pytest.raises(TokenizationError, match="changed by nfc"):
            CharTokenizer(Vocabulary(["a", "\u212b"]), LayoutKind.CTC)
        CharTokenizer(Vocabulary(["\u212b"]), LayoutKind.CTC, normalization=NormalizationPolicy.IDENTITY)

    def test_whitespace_is_kept(self) -> None:
        tokenizer = CharTokenizer(Vocabulary(" \tab"), LayoutKind.CTC)
        assert tokenizer.decode(tokenizer.encode(" a\tb  ").ids) == " a\tb  "

    def test_persistence(self) -> None:
        tokenizer = self.tokenizer(LayoutKind.AUTOREGRESSIVE, unknown=UnknownPolicy.REPLACE)
        data = json.loads(json.dumps(tokenizer.to_dict()))
        restored = CharTokenizer.from_dict(data)
        assert restored.vocabulary == tokenizer.vocabulary
        assert restored.layout == tokenizer.layout
        assert restored.encode("kůň X") == tokenizer.encode("kůň X")
        with pytest.raises(TokenizationError, match="unsupported"):
            CharTokenizer.from_dict({**data, "format_version": 99})
        with pytest.raises(TokenizationError, match="invalid"):
            CharTokenizer.from_dict({**data, "layout": "bogus"})

    def test_from_config(self) -> None:
        tokenizer = tokenizer_from_config(
            Vocabulary("ab\ufffd"), LayoutKind.CTC, TextConfig(unknown="replace")
        )
        assert tokenizer.decode(tokenizer.encode("abc").ids) == "ab\ufffd"


MODELS = os.environ.get("PERO_TRAINING_MODELS")


@pytest.mark.skipif(not MODELS, reason="set PERO_TRAINING_MODELS to a directory of PERO OCR models")
def test_existing_pero_vocabularies_work_with_nfc() -> None:
    engines = sorted(Path(str(MODELS)).glob("*/ocr_engine.json"))
    assert engines
    for engine in engines:
        vocabulary = Vocabulary.from_pero_engine(engine)
        assert vocabulary.report_normalization(NormalizationPolicy.NFC) == {}, engine
        for layout in LayoutKind:
            CharTokenizer(vocabulary, layout, unknown=UnknownPolicy.REPLACE)
