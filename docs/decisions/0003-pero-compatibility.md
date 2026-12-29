# 0003 PERO OCR compatibility target

**Status:** accepted (2026-12-24). CTC export implemented by #9, Transformer (encoder–decoder) export by
#11 ([export](../export.md)).

## Decision

- Exported models are tested against **pero-ocr 0.8.0** (pinned; bumped deliberately, with the
  compatibility matrix updated). Compatibility is claimed only when an integration test with the
  unmodified engine passes.
- Phase A provides two PERO-compatible families: a **CTC** model and a **Transformer encoder–decoder**.
  Their exported TorchScript interfaces follow pero-ocr's `docs/architecture.md`:
  - input `[lines, 3, line_px_height, width]`, BGR, float 0–1, padded to a common width (multiple of 32
    plus 32 px on each side);
  - CTC: `model(x)` → `[lines, characters + 1, width / 4]`, blank last, 4× horizontal subsampling;
  - Transformer (`exported: true`): `encode(x)`, `adapt(encoded)`, `decode_step(encoded, prefix)` →
    `[lines, characters + 2]` (characters, sentence boundary, ignored symbol); input at least 1088 px
    wide.
  The export is an adapter around the native model; PERO's constraints do not restrict native models.
- **Narrow legacy support.** This repository is a clean reference, not a port of every experimental PERO
  path. Supported: existing exported TorchScript models as an inference-only reference for parity tests,
  and a cleanly reimplemented VGG-LSTM CTC architecture. Other legacy architectures are listed as
  unsupported.
- **Text normalization**: NFC (default) and identity. The vocabularies of existing PERO models are
  NFC-consistent; NFKC would change symbols they output (ſ, ϲ, Ϲ, ϵ, ˛).
