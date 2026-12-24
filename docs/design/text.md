# Text: normalization, vocabularies and tokenization

Code: `pero_training/text/`. Config: the `text` section.

## Raw and normalized text

Datasets store the raw transcription unchanged. Training targets and evaluation use **normalized** text.
Supported policies:

| Policy | Meaning |
|---|---|
| `nfc` (default) | Unicode NFC. The vocabularies of existing PERO models are NFC-consistent. |
| `identity` | No change. For data whose exact code points matter. |

NFD, NFKC and NFKD are not implemented; add them when a concrete need appears. NFKC in particular changes
symbols PERO models output (ſ → s, ϲ → ς, Ϲ → Σ, ϵ → ε, ˛ → space + combining ogonek). No policy lowercases, strips
diacritics or changes whitespace.

## Offset mapping

`NormalizedText.from_raw(raw, policy)` returns the normalized text and a mapping between raw and
normalized offsets. NFC can merge code points (`e` + U+0301 → `é`), split them (U+0344 → U+0308 U+0301)
and reorder combining marks, so the mapping is defined on **groups**: the smallest consecutive pieces of
raw text that normalize independently. Each raw group corresponds to one normalized group.

- `to_raw_span(start, end)` / `to_normalized_span(start, end)` map a span and expand it to whole groups.
  A span inside a group (e.g. only the combining acute of `é`) has no exact counterpart; it maps to the
  whole group rather than being split by guessing.
- `is_raw_boundary(offset)` tells whether raw text may be cut at `offset` without changing its
  normalization. Window text selection (#10) cuts only at such boundaries.

A group is a base character with its combining marks, extended when normalization composes across
characters (Hangul jamo, some Indic vowel signs).

## Vocabularies

`Vocabulary` is an ordered list of distinct single code points; the order defines text token IDs.

- `Vocabulary.build(texts, policy, min_count, extra_symbols)`: normalized symbols sorted by code point,
  so the result does not depend on text order.
- `Vocabulary.from_pero_engine(path)`: the exact character order of a PERO model (`ocr_engine.json`).
  Orders differ between PERO models, e.g. the 2025 Transformers insert U+0366 and drop U+101027 compared
  with the CTC models, so a vocabulary is always imported, never reconstructed.
- `report_normalization(policy)` lists symbols the policy would change. A tokenizer refuses such a
  vocabulary: those symbols could never be produced from normalized text.

In PERO vocabularies U+FFFD is an ordinary symbol (index 0); U+101010–U+101027 are private-use symbols
treated as opaque characters.

## Tokenization

`CharTokenizer` normalizes text and makes one token per code point. Each token in an `Encoding` carries
the raw span it comes from; tokens produced from one raw group (one-to-many normalization) share that
group's span.

Special tokens follow PERO's layout (`TokenLayout`), so exported models need no ID remapping:

| Layout | Text tokens | Special tokens | Classes |
|---|---|---|---|
| `ctc` | `0 .. N-1` | blank `N` | `N + 1` |
| `autoregressive` | `0 .. N-1` | sentence boundary `N` (BOS and EOS), padding `N + 1` | `N + 2` |

`decode` accepts text tokens only: callers strip BOS/EOS/padding and collapse CTC paths first.

**Unknown symbols** (`text.unknown`):

- `error` (default): encoding fails and names the symbol (`U+XXXX NAME`) and its raw offset. Data
  preparation reports such lines instead of training on silently changed targets.
- `replace`: unknown symbols become `text.unknown_symbol` (U+FFFD by default), which must be in the
  vocabulary.

Tokenizers are stored as JSON (`to_dict`/`from_dict`, with `format_version`) in checkpoints and inference
bundles.

Subword tokenizers are not implemented yet; they will be added behind the same encode/decode and offset
contract when an autoregressive model needs them.

## Reading order and direction

Text is in logical (storage) order. Positions are supported for left-to-right lines only. Right-to-left
and mixed-direction lines are stored and tokenized losslessly, but alignment, window cropping and
grounding do not support them yet.
