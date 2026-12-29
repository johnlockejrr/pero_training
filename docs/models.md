# Models

`model.type` selects the family: `ctc` (default) or `encoder_decoder`. Both consist of an image backbone, a
sequence encoder and an output head, and share the trainer, the evaluator and the
[visual sequence contract](design/contracts.md#visual-sequences). In eval mode a line gets the same result alone
and in any batch.

## Backbone

`model.backbone` (`VggBackbone`): `blocks` of `convs` 3×3 convolutions with an activation and max pooling by
`pool` (rows, columns), dropout after each block, batch normalization at the end, then the maximum over the
remaining rows.

- The product `s` of the column pools is the horizontal stride. Frame `t` covers input columns
  `[s·t, s·(t+1))`. PERO OCR expects stride 4 for CTC models.
- A sample has `ceil((context_width − s/2) / s)` valid frames. Columns beyond its context width are zeroed after
  every convolution.

## Sequence encoders

| `model.encoder.type` | Description |
|---|---|
| `multiscale_rnn` (default) | bidirectional LSTM or GRU (`cell`) stacks of `layers` layers at `scales` temporal resolutions 1, 1/2, 1/4, …, upsampled and summed, then `final_layers` more; packed sequences |
| `transformer` | `layers` pre-norm self-attention blocks (`dim`, `heads`, `ff`, `dropout`) with sinusoidal positions and padding masked; no maximum line length |
| `none` | the backbone features directly |

## CTC

`CtcModel` adds a 1D convolution of width `output_kernel` to the classes: text tokens, then the blank
([layout](design/text.md#tokenization)). The default config is PERO OCR's `VGG_LSTM_B64_L17_S4_CB4` (17.1M
parameters with 511 characters) and gives [identical logits](experiments/2026_12_24_legacy_ctc_import_parity.md)
with the same weights.

### CTC loss and decoding

- **Loss** (`ctc_loss`, always FP32): each line's loss is divided by its target length and averaged over the
  feasible lines. A line is **infeasible** if it has fewer frames than its target needs: its length plus one blank
  between equal neighbours. Such lines are excluded and counted, never silently zeroed.
- **Decoding** (`greedy_decode`): the best class per frame, repeats merged, blanks dropped. Tokens keep their frame
  ranges, which `token_spans` maps to crop x. The confidence is the geometric mean of the best-class
  probabilities.

## Encoder–decoder

`EncoderDecoderModel` adds an autoregressive Transformer decoder (`model.decoder`: `dim`, `heads`, `layers`,
`ff`, `dropout`, `label_smoothing`, `max_length`) of pre-norm blocks with causal self-attention and masked
cross-attention. Any encoder works natively; the PERO export needs `transformer` or `none`.

- **Training:** teacher forcing. The decoder reads `[boundary, t1 … tn]` and predicts `[t1 … tn, boundary]`. The
  loss is FP32 cross-entropy, averaged over each line's tokens and then over lines. Lines without any visual token
  are excluded and counted.
- **Inference:** greedy, until the boundary token or `max_length` tokens (default 512). There is no key/value cache.
  Lines cut by the limit are reported as `unterminated`.
- **Reference model:** `configs/models/encoder_decoder_small.yaml`, stride 8, 4 + 4 layers of width 256, 10.0M
  parameters.

**It does not yet read real handwriting when trained from scratch on a small set**, although it learns rendered
text. The [cause is open](experiments/2026_12_25_encoder_decoder_from_scratch.md) and investigated in
[#11](https://github.com/michal-hradis/pero_training/issues/11).

## Checkpoints

A checkpoint is one file with the resolved config, the tokenizer and the weights, plus the trainer's state under
`training`. `load_model(path)` accepts checkpoints and [inference bundles](export.md#inference-bundle).

Training weights of PERO's `VGG_LSTM_B64_L17_S4_CB4` models can be converted; other legacy architectures cannot:

```bash
pero-training model import-legacy ocr_engine.json training/checkpoint_1405000.pth --output model.pt
```
