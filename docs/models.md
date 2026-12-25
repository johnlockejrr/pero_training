# Models

`pero_training.models` holds the recognition models. All models take model input (float line images
`[B, 3, H, W]` with per-sample context widths, see [contracts](design/contracts.md)) and are evaluated
through a recognizer ([evaluation](evaluation.md)). `model.type` selects the family: `ctc` (the
default) or `encoder_decoder`; both share the backbones and sequence encoders, the trainer and the
evaluator.

## CTC baseline

`CtcModel` = image backbone → sequence encoder → 1D convolution to `classes` logits per frame. The
default `model` config reproduces PERO OCR's `VGG_LSTM_B64_L17_S4_CB4` (17.1M parameters with 511
characters); with the same weights it gives the same logits as the exported PERO model.

**Backbone** (`model.backbone`, `VggBackbone`). VGG `blocks`, each `convs` 3×3 convolutions with an
activation and max pooling by `pool` (rows, columns), dropout after each block, batch normalization at
the end, then the maximum over the remaining rows. The default pools rows by 16 and columns by 4: a 48 px
line gives 3 rows and one frame per 4 input columns. The horizontal stride is the product of the column
pools; PERO OCR 0.8.0 expects 4 for every CTC model, so an exported model needs it.

Frame `t` covers input columns `[s·t, s·(t+1))` and is centred at `x = s·t + s/2`. A sample has
`ceil((context_width − s/2) / s)` valid frames (`tokens_within`), at most the frames the network
produces.

**Batch padding** is masked: the input is padded to a multiple of the stride (at least one stride),
and input columns and, after each convolution, feature columns beyond a sample's context width are
zeroed, as the convolutions' zero padding would do for a line alone. In eval mode a line is recognized
the same alone and in any batch, so results do not depend on batch limits. Inputs whose width is a
multiple of the stride and that need no padding are processed exactly as by PERO's network. A sample
with context width 0 has no valid frames and decodes to empty text.

**Encoder** (`model.encoder`). `multiscale_rnn`: bidirectional LSTM (or GRU, `cell`) stacks of `layers`
layers at `scales` temporal resolutions 1, 1/2, 1/4, … (max pooling by 2), upsampled by repetition and
summed, then `final_layers` more bidirectional layers. They run on packed sequences, so the backward
direction starts at each sample's last valid frame. `none` uses the backbone features directly.
`transformer`: self-attention, see [below](#transformer-encoder); its section has its own keys (`dim`,
`heads`, `layers`, `ff`, `dropout`).

**Output.** A 1D convolution of width `output_kernel` to the CTC classes: text tokens `0 … N−1` and the
blank `N` last, PERO's layout (see [text](design/text.md)).

## Transformer encoder

`model.encoder: {type: transformer, dim, heads, layers, ff, dropout}` (`TransformerSequenceEncoder`,
blocks in `pero_training/models/attention.py`): a linear projection of the backbone features to `dim`,
sinusoidal positions of the visual tokens (token `t` gets position `t`; no learned table, so no maximum
line length), dropout, `layers` pre-norm blocks (`x + attention(norm(x))`, `x + feed_forward(norm(x))`
with a GELU feed-forward of width `ff`) and a final layer norm. Attention uses PyTorch's
`scaled_dot_product_attention`, which picks a fused kernel where one is available. Keys beyond a
sample's context length are masked, so a line is encoded the same alone and in any batch; outputs on
padding are zero. It works with both model types.

## Loss and decoding

`ctc_loss(output, targets)` runs in FP32 with autocast disabled. Each sample's loss is divided by its
target length; the batch loss is the mean over feasible samples (`CtcLoss.loss`; `CtcLoss.total` is
its numerator, which training normalizes over a whole step, see [training](training.md)). A sample is **infeasible** when it has
fewer valid frames than its target needs (its length plus one blank between each pair of equal adjacent
tokens), e.g. after horizontal narrowing by augmentation. Infeasible samples are excluded and counted
(`CtcLoss.excluded`), never silently zeroed. An empty target is valid (all blanks). Unknown symbols are
handled by the tokenizer (`text.unknown`) before targets exist.

`greedy_decode(output)` takes the best class per valid frame, merges repeats and drops blanks. Each
decoded token keeps its frame range; `token_spans` maps it to crop x through the sample placement
(frames `[a, b)` cover input `[s·a, s·b)`). The confidence is the geometric mean of the best-class
probabilities over the valid frames. `CtcOutput.log_probs()` gives the frame log-probabilities (FP32) and
`lengths`, e.g. for forced alignment.

`CtcRecognizer(model, tokenizer, dtype=None)` is the recognizer for evaluation; `dtype` (e.g.
`torch.bfloat16`) runs the model under autocast.

## Encoder–decoder

`EncoderDecoderModel` (`model.type: encoder_decoder`) = backbone → sequence encoder → autoregressive
Transformer decoder (`model.decoder: {dim, heads, layers, ff, dropout, label_smoothing, max_length}`,
filled in with defaults when the type is set). The decoder embeds the tokens, adds sinusoidal positions
and runs `layers` pre-norm blocks of causal self-attention, cross-attention to the encoder output (keys
beyond each sample's context length masked) and a feed-forward, then a final layer norm and a linear
layer to the classes. The encoder output is projected to the decoder width if they differ. Any encoder
works natively; the PERO export needs `transformer` or `none`.

**Token layout.** PERO's autoregressive layout: text tokens `0 … N−1`, the sentence boundary `N` (both
the start and the end of a line) and padding `N + 1`. The tokenizer chooses it from `model.type`.

**Training.** Teacher forcing (`teacher_forcing`): the decoder reads `[boundary, t1 … tn]` and predicts
`[t1 … tn, boundary]`. `sequence_loss` is the cross-entropy in FP32 (autocast off, optional
`label_smoothing`), averaged over each line's predicted tokens (its end included) and then over lines,
like the length-normalized CTC loss; padding positions are ignored. A line whose crop gives no visual
token cannot be read and is excluded and counted, like an infeasible CTC line.

**Inference.** `greedy_generate` starts every line with the boundary token and appends the most
probable token (never padding) until every line has produced the boundary or `max_length` tokens (the
end included; `decoder.max_length`, default 512). The decoder reruns over the whole prefix at every step,
which is also what the PERO engine does; a key/value cache can be added later without changing the
export. The confidence is the geometric mean of the chosen tokens' probabilities. A line is transcribed
the same alone and in any batch. `EncoderDecoderRecognizer(model, tokenizer, dtype=None,
max_length=None)` is the recognizer; it counts the lines cut by the length limit (`unterminated`,
reported by `evaluate model` as `inference.unterminated_lines`).

**Reference configuration.** `configs/models/encoder_decoder_small.yaml`: VGG backbone with horizontal
stride 8 (64-128-256-256 channels, 3 rows left of a 48 px line), 4 encoder and 4 decoder layers of width
256 with 4 heads and feed-forward 1024: 10.0M parameters with 511 characters (backbone 2.3M, encoder
3.2M, decoder 4.5M). It exports to PERO OCR's Transformer engine ([export](export.md)). Larger and
modern variants, benchmarks and throughput measurements follow in #11 phase B.

**Small datasets (open question).** Trained from scratch for 12,000 steps on the 3,710 training lines
of the Brno handwriting set, the reference model did not learn to read: it produced fluent text of the
training transcriptions largely independent of the image, with CER ≈ 89% on the training lines
themselves as well as on validation. On rendered random strings, where text cannot be memorized, the
same model and trainer reach 1.5% CER on unseen lines after 3,000 steps, which shows that the pipeline
can learn visual recognition. It does not show that too little data is the only cause of the
handwriting failure; a decoder relying on its language model is a hypothesis. #11 phase B investigates
it: teacher-forced cross-entropy and greedy training-set CER during training, shuffled images with
unchanged targets, larger real handwriting data, an optional auxiliary CTC loss on the encoder, and
initialization from a trained CTC model.

## Checkpoints

`save_checkpoint(path, config, tokenizer, model, training=None)` writes one file with the resolved
config, the tokenizer (vocabulary, layout, normalization) and the weights; `load_checkpoint` rebuilds the
model from them (`build_model` picks the family from `model.type`; the tokenizer's layout must be the
one the type needs). Checkpoints are loaded with `weights_only=True`. The trainer may store its state under
`training`. For inference, `load_model(path)` accepts a checkpoint or an inference bundle; bundles and
the PERO OCR export are described in [export](export.md).

## PERO weights

```bash
pero-training model import-legacy ocr_engine.json training/checkpoint_1405000.pth --output model.pt
```

converts the training weights (`checkpoint_*.pth`, a state dict) of a `VGG_LSTM_B64_L17_S4_CB4` model
into a checkpoint with the model's characters (in PERO's order), line height and vertical scale. Other
legacy architectures are not supported.
