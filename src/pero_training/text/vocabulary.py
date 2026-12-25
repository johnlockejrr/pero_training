"""Ordered character vocabularies.

A vocabulary is plain data: an ordered list of distinct symbols, each a single Unicode code point. The
order defines the IDs of text tokens ``0 .. len - 1``; special tokens (CTC blank, sentence boundary,
padding) are placed after them by :class:`~pero_training.text.tokenizer.TokenLayout`, as PERO OCR does.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from pero_training.text.normalization import NormalizationPolicy, normalize


class VocabularyError(ValueError):
    pass


class Vocabulary:
    __slots__ = ("_index", "symbols")

    def __init__(self, symbols: Iterable[str]) -> None:
        self.symbols: tuple[str, ...] = tuple(symbols)
        for symbol in self.symbols:
            if len(symbol) != 1:
                raise VocabularyError(f"vocabulary symbols must be single code points, got {symbol!r}")
        self._index = {symbol: index for index, symbol in enumerate(self.symbols)}
        if len(self._index) != len(self.symbols):
            duplicates = [s for s, n in Counter(self.symbols).items() if n > 1]
            raise VocabularyError(f"duplicate vocabulary symbols: {duplicates!r}")

    def __len__(self) -> int:
        return len(self.symbols)

    def __iter__(self) -> Iterator[str]:
        return iter(self.symbols)

    def __contains__(self, symbol: object) -> bool:
        return symbol in self._index

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vocabulary) and self.symbols == other.symbols

    def __hash__(self) -> int:
        return hash(self.symbols)

    def __repr__(self) -> str:
        return f"Vocabulary({len(self)} symbols)"

    def index(self, symbol: str) -> int:
        return self._index[symbol]

    def get(self, symbol: str) -> int | None:
        return self._index.get(symbol)

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        policy: NormalizationPolicy = NormalizationPolicy.NFC,
        min_count: int = 1,
        extra_symbols: Iterable[str] = (),
    ) -> Vocabulary:
        """Deterministic vocabulary of the normalized texts: symbols seen at least ``min_count`` times
        plus ``extra_symbols``, sorted by code point (independent of text order and of hash seeds)."""
        counts: Counter[str] = Counter()
        for text in texts:  # streamed: texts are not kept
            counts.update(normalize(text, policy))
        return cls.from_counts(counts, min_count, extra_symbols)

    @classmethod
    def from_counts(
        cls, counts: Mapping[str, int], min_count: int = 1, extra_symbols: Iterable[str] = ()
    ) -> Vocabulary:
        """The vocabulary of :meth:`build` from symbol counts of normalized texts."""
        symbols = {symbol for symbol, count in counts.items() if count >= min_count}
        symbols.update(extra_symbols)
        return cls(sorted(symbols))

    def report_normalization(self, policy: NormalizationPolicy) -> dict[str, str]:
        """Symbols that ``policy`` would change (symbol → normalized form): such symbols can never be
        produced from normalized text, and their presence means the vocabulary assumes another policy."""
        changed = {}
        for symbol in self.symbols:
            normalized = normalize(symbol, policy)
            if normalized != symbol:
                changed[symbol] = normalized
        return changed

    # Persistence --------------------------------------------------------------------------------------

    def to_json(self) -> list[str]:
        return list(self.symbols)

    @classmethod
    def from_json(cls, data: Any) -> Vocabulary:
        if not isinstance(data, list) or not all(isinstance(s, str) for s in data):
            raise VocabularyError("a vocabulary must be a JSON list of strings")
        return cls(data)

    @classmethod
    def from_pero_engine(cls, path: str | Path) -> Vocabulary:
        """The exact ordered character list of a PERO OCR model (its ``ocr_engine.json``)."""
        try:
            config = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise VocabularyError(f"cannot read PERO engine config {path}: {error}") from None
        if "characters" not in config:
            raise VocabularyError(f"{path} has no 'characters' list")
        return cls.from_json(config["characters"])


def describe_symbol(symbol: str) -> str:
    """``U+XXXX NAME`` for messages and reports (private-use symbols have no name)."""
    return f"U+{ord(symbol):04X} {unicodedata.name(symbol, '<unnamed>')}"
