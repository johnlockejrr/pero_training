# Models

`model.type` selects the family: `ctc` (default), `encoder_decoder` or `decoder_only`. All consist of an image
backbone, a sequence encoder and an output head, and share the trainer, the evaluator and the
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
- **Inference:** greedy, until the boundary token or `max_length` tokens (default 512). Lines cut by the limit are
  reported as `unterminated`. `EncoderDecoderRecognizer` decodes with a key/value cache, and on CUDA each step is
  replayed as a CUDA graph (`models/cached_decoding.py`; `graphs=False` turns graphs off, `cached=False` reruns the
  whole prefix each step). A small decoder is otherwise limited by how fast the host launches kernels, which graphs
  avoid: a batch of 64 windows decoded 6.5 times faster
  ([benchmark](experiments/2026_12_31_windowed_inference_on_bmod.md#decoding-with-a-keyvalue-cache-and-cuda-graphs)). The results equal those without the cache in FP32 (tested). Under BF16, rare near-ties may break
  differently because the sums are rounded in another order.
- **Reference model:** `configs/models/encoder_decoder_small.yaml`, stride 8, 4 + 4 layers of width 256, 10.0M
  parameters.

### Auxiliary CTC loss

**Use it when training from scratch, above all on little data:** `model.auxiliary_ctc: {weight: 0.3}` (off by default).
Without it the model first learns to write plausible text that ignores the image, and on a small set it generalizes
poorly even after that ([comparison](experiments/2026_12_29_auxiliary_ctc_loss.md)).

- A CTC head on the encoder (a 1D convolution of width `model.output_kernel`) adds `weight` times the
  [CTC loss](#ctc-loss-and-decoding) to the decoder's loss.
- A line with too few visual tokens for its text gets no CTC term but keeps its decoder term.
- The head is used only in training. Decoding ignores it and PERO exports leave it out; the native
  [bundle](export.md#inference-bundle) keeps it, as it stores the whole model.

### Encoder from a CTC model

`pero-training train --init-encoder CTC_CHECKPOINT` copies the backbone and the encoder of a trained CTC model into a
new encoder–decoder.

- `model.backbone`, `model.encoder` and `preprocessing` must be equal, dropout aside. Otherwise the error names every
  difference.
- The auxiliary head is copied too if characters and `output_kernel` are the same. The decoder starts from random weights.
- The universal PERO model has a recurrent encoder, so a model built on it cannot be exported to PERO.

## Decoder-only

`DecoderOnlyModel` (`model.type: decoder_only`) has one Transformer stack (`model.decoder` settings) instead of an
encoder and a decoder. The backbone's features, projected to the stack's width, form a **visual prefix**; the
sentence boundary and the text follow in the same sequence. The sequence encoder is usually `none`; set it
(`model.encoder: {type: none}`), because the default of `configs/base.yaml` is PERO's recurrent encoder.

- **Attention:** text tokens attend to the line's whole prefix and to earlier text. Prefix tokens attend to the
  whole prefix (`model.prefix_attention: bidirectional`, the default) or only to earlier prefix tokens (`causal`, a
  plain causal decoder over the concatenation). Prefix tokens never attend to text, and batch padding is never
  attended to.
- **Positions:** sinusoidal over each line's own sequence (prefix token `t` gets `t`, text token `i` gets
  `prefix length + i`), plus a learned vector for prefix and one for text tokens.
- **Compared with the encoder–decoder:** the same layers serve image and text, and every text token attends to the
  image at every layer through self-attention instead of cross-attention. Sequences are longer (prefix plus text),
  so attention costs grow with both.
- **Training:** the encoder–decoder's objective (teacher forcing, loss only on text positions).
- **Inference:** greedy with a key/value cache. The prefix runs once, then each step adds one token; on CUDA the
  step is replayed as a CUDA graph like the encoder–decoder's (`DecoderOnlyRecognizer(graphs=False)` turns graphs
  off, `cache=False` reruns the whole sequence each step). The result equals rerunning the whole sequence (tested);
  a batch of 64 lines of up to 86 tokens decodes 4.8 times faster than without graphs (BF16, the default limit of
  512), but a batch whose lines all end at once pays about 20 ms for capturing the graph
  ([benchmark](experiments/2026_12_31_training_throughput_on_bmod.md#decoder-only-decoding)).
- **Export:** the native [bundle](export.md#inference-bundle) only; there is no PERO OCR engine for it.
- **Reference model:** `configs/models/decoder_only_small.yaml`, the backbone of the encoder–decoder preset and 8
  layers of width 256, 9.0M parameters.
- **Evidence:** on B-MOD a 9.8M decoder-only model reaches 2.75% CER against 2.22% for the encoder–decoder without
  auxiliary CTC, and 1.19% with it ([report](experiments/2026_12_30_decoder_only_on_bmod.md)). Prefer the
  encoder–decoder with auxiliary CTC.

## Checkpoints

A checkpoint is one file with the resolved config, the tokenizer and the weights, plus the trainer's state under
`training`. `load_model(path)` accepts checkpoints and [inference bundles](export.md#inference-bundle).

Training weights of PERO's `VGG_LSTM_B64_L17_S4_CB4` models can be converted; other legacy architectures cannot:

```bash
pero-training model import-legacy ocr_engine.json training/checkpoint_1405000.pth --output model.pt
```
