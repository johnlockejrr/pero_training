# Models

`pero_training.models` holds the recognition models. All models take model input (float line images
`[B, 3, H, W]` with per-sample context widths, see [contracts](design/contracts.md)) and are evaluated
through a recognizer ([evaluation](evaluation.md)).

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

**Output.** A 1D convolution of width `output_kernel` to the CTC classes: text tokens `0 … N−1` and the
blank `N` last, PERO's layout (see [text](design/text.md)).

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

## Checkpoints

`save_checkpoint(path, config, tokenizer, model, training=None)` writes one file with the resolved
config, the tokenizer (vocabulary, layout, normalization) and the weights; `load_checkpoint` rebuilds the
model from them. Checkpoints are loaded with `weights_only=True`. The trainer may store its state under
`training`. For inference, `load_model(path)` accepts a checkpoint or an inference bundle; bundles and
the PERO OCR export are described in [export](export.md).

## PERO weights

```bash
pero-training model import-legacy ocr_engine.json training/checkpoint_1405000.pth --output model.pt
```

converts the training weights (`checkpoint_*.pth`, a state dict) of a `VGG_LSTM_B64_L17_S4_CB4` model
into a checkpoint with the model's characters (in PERO's order), line height and vertical scale. Other
legacy architectures are not supported.
