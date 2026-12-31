"""Character tokenization with special-token layouts and raw-text offsets.

Text is normalized (with an offset map, :mod:`pero_training.text.normalization`) and split into code
points; each code point becomes one token. Every token carries the raw-text span it comes from, so
predictions, alignments and window crops can always be related to the stored transcription.

Special tokens follow PERO OCR's layout, so exported models need no ID remapping:

* CTC: text tokens ``0 .. N-1``, blank ``N``.
* Autoregressive: text tokens ``0 .. N-1``, sentence boundary ``N`` (used as both BOS and EOS), padding
  ``N + 1`` (PERO's "ignored symbol").

Text tokens never collide with special IDs because they are, by construction, ``< N``.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from pero_training.config import TextConfig
from pero_training.contracts import TargetBatch
from pero_training.text.normalization import NormalizationPolicy, NormalizedText, normalize
from pero_training.text.vocabulary import Vocabulary, VocabularyError, describe_symbol

TOKENIZER_FORMAT_VERSION = 1


class TokenizationError(ValueError):
    pass


class UnknownPolicy(enum.StrEnum):
    ERROR = "error"  # unknown symbols are errors (the default: no silent changes of targets)
    REPLACE = "replace"  # unknown symbols become ``unknown_symbol``, which must be in the vocabulary


class LayoutKind(enum.StrEnum):
    CTC = "ctc"
    AUTOREGRESSIVE = "autoregressive"


@dataclass(frozen=True, slots=True)
class TokenLayout:
    """IDs of special tokens after ``num_text`` text tokens; ``None`` where a layout has no such token."""

    kind: LayoutKind
    num_text: int
    blank: int | None
    bos: int | None
    eos: int | None
    pad: int

    @classmethod
    def for_kind(cls, kind: LayoutKind, num_text: int) -> TokenLayout:
        if kind is LayoutKind.CTC:
            return cls(kind, num_text, blank=num_text, bos=None, eos=None, pad=num_text)
        return cls(kind, num_text, blank=None, bos=num_text, eos=num_text, pad=num_text + 1)

    @property
    def size(self) -> int:
        """Number of output classes a model needs."""
        return self.num_text + (1 if self.kind is LayoutKind.CTC else 2)

    def is_text(self, token: int) -> bool:
        return 0 <= token < self.num_text


@dataclass(frozen=True, slots=True)
class Encoding:
    """Token IDs of a text and, per token, the raw-text span ``[start, end)`` it comes from.

    Several tokens share a raw span when normalization split one raw group into several code points.
    """

    ids: tuple[int, ...]
    raw_spans: tuple[tuple[int, int], ...]
    normalized: NormalizedText


class CharTokenizer:
    """Code point tokenizer over a :class:`Vocabulary`."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        layout: LayoutKind,
        normalization: NormalizationPolicy = NormalizationPolicy.NFC,
        unknown: UnknownPolicy = UnknownPolicy.ERROR,
        unknown_symbol: str = "\ufffd",
    ) -> None:
        self.vocabulary = vocabulary
        self.layout = TokenLayout.for_kind(LayoutKind(layout), len(vocabulary))
        self.normalization = normalization = NormalizationPolicy(normalization)  # also accepts strings
        self.unknown = unknown = UnknownPolicy(unknown)
        self.unknown_symbol = unknown_symbol
        self._unknown_id: int | None = None
        if unknown is UnknownPolicy.REPLACE:
            self._unknown_id = vocabulary.get(unknown_symbol)
            if self._unknown_id is None:
                raise TokenizationError(
                    f"unknown policy 'replace' needs {describe_symbol(unknown_symbol)} in the vocabulary"
                )
        changed = vocabulary.report_normalization(normalization)
        if changed:
            listed = ", ".join(describe_symbol(s) for s in list(changed)[:5])
            raise TokenizationError(
                f"{len(changed)} vocabulary symbols are changed by {normalization} normalization and could "
                f"never be produced ({listed}); use a matching normalization policy"
            )

    def encode(self, raw: str) -> Encoding:
        """Normalize ``raw`` and map each code point to a token (see :class:`UnknownPolicy`)."""
        normalized = NormalizedText.from_raw(raw, self.normalization)
        ids = []
        spans = []
        for position, symbol in enumerate(normalized.text):
            token = self.vocabulary.get(symbol)
            if token is None:
                if self._unknown_id is None:
                    raw_start, _ = normalized.to_raw_span(position, position + 1)
                    raise TokenizationError(
                        f"symbol {describe_symbol(symbol)} at raw offset {raw_start} is not in the vocabulary"
                    )
                token = self._unknown_id
            ids.append(token)
            spans.append(normalized.to_raw_span(position, position + 1))
        return Encoding(tuple(ids), tuple(spans), normalized)

    def encode_ids(self, raw: str) -> tuple[int, ...]:
        """The token IDs of :meth:`encode` without the offset mapping, which costs most of its time (the
        training loop needs IDs only). Falls back to :meth:`encode` to report an unknown symbol."""
        get = self.vocabulary.get
        ids = [get(symbol) for symbol in normalize(raw, self.normalization)]
        if None in ids:
            if self._unknown_id is None:
                return self.encode(raw).ids  # raises with the raw offset of the symbol
            ids = [self._unknown_id if token is None else token for token in ids]
        return tuple(ids)  # type: ignore[arg-type]

    def targets(self, texts: Sequence[str]) -> TargetBatch:
        """Padded target IDs of raw ``texts`` (text tokens only; layouts that need BOS/EOS add them in
        the model family)."""
        encoded = [self.encode_ids(text) for text in texts]
        lengths = torch.tensor([len(ids) for ids in encoded], dtype=torch.int64)
        ids = torch.full((len(encoded), max([1, *lengths.tolist()])), self.layout.pad, dtype=torch.int64)
        for row, tokens in enumerate(encoded):
            ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
        return TargetBatch(ids, lengths, self.layout.pad)

    def unknown_symbols(self, raw: str) -> set[str]:
        """Normalized symbols of ``raw`` that are not in the vocabulary (for data reports)."""
        return {s for s in NormalizedText.from_raw(raw, self.normalization).text if s not in self.vocabulary}

    def decode(self, ids: Sequence[int]) -> str:
        """Text of a sequence of text token IDs. Special or out-of-range IDs are errors: callers strip
        BOS/EOS/padding and collapse CTC paths first."""
        symbols = self.vocabulary.symbols
        for token in ids:
            if not self.layout.is_text(token):
                raise TokenizationError(
                    f"token {token} is not a text token (text tokens are < {len(symbols)})"
                )
        return "".join(symbols[token] for token in ids)

    # Persistence --------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": TOKENIZER_FORMAT_VERSION,
            "type": "char",
            "layout": str(self.layout.kind),
            "normalization": str(self.normalization),
            "unknown": str(self.unknown),
            "unknown_symbol": self.unknown_symbol,
            "vocabulary": self.vocabulary.to_json(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharTokenizer:
        if data.get("format_version") != TOKENIZER_FORMAT_VERSION or data.get("type") != "char":
            raise TokenizationError(
                f"unsupported tokenizer format {data.get('type')!r} version {data.get('format_version')!r}"
            )
        try:
            return cls(
                Vocabulary.from_json(data["vocabulary"]),
                layout=LayoutKind(data["layout"]),
                normalization=NormalizationPolicy(data["normalization"]),
                unknown=UnknownPolicy(data["unknown"]),
                unknown_symbol=data["unknown_symbol"],
            )
        except (KeyError, ValueError, VocabularyError) as error:
            raise TokenizationError(f"invalid tokenizer data: {error}") from None


def tokenizer_from_config(vocabulary: Vocabulary, layout: LayoutKind, text: TextConfig) -> CharTokenizer:
    """A character tokenizer configured by the ``text`` config section."""
    return CharTokenizer(
        vocabulary,
        layout,
        normalization=NormalizationPolicy(text.normalization),
        unknown=UnknownPolicy(text.unknown),
        unknown_symbol=text.unknown_symbol,
    )
