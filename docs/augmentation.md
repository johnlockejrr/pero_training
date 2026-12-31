# Augmentation

Training-time augmentation, configured by the `augmentation` section. Validation, evaluation and inference never
augment. The text never changes.

| Stage | Where | What |
|---|---|---|
| per record | loader workers, `RecordAugmenter` in `LineCollator` | geometry, then JPEG |
| per batch | training device, `PixelAugmenter` in `model_input` | low resolution, blur, motion blur, stroke width, contrast, brightness, gamma, tint, saturation, grayscale, shading, binarization, quantization, inversion, noise, speckle |

Preview the settings on your data before training:

```bash
pero-training data augment-preview DATASET --output preview.png -o augmentation.preset=handwriting \
    --lines 12 --variants 4
```

Each row shows a line's plain input (green bar), its augmented variants and its transcription.

## Presets

`augmentation.preset` is `none` (default), `printed` or `handwriting`. The presets are conservative starting
points, not tuned values. Values set explicitly take precedence, so set only what you change:

```yaml
augmentation:
  preset: handwriting
  geometry: {slant: 0.1}
  pixel: {jpeg: {probability: 0.0}}
```

A preset has no effect in a config that already sets all its values, such as a resolved config whose preset was
changed. Loading such a config warns.

## Geometry

A line is resampled as if the cropper had been given slightly different geometry
(`pero_training/augment/geometry.py`). For a plain crop with its baseline at row `b`, output pixel `(u, v)`
samples the stored image at

- `x = margin_columns + source_x[u] + slant · (b − v)`
- `y = margin_rows + b + (v − b − shift[u]) / vertical_scale`

| Key | Meaning |
|---|---|
| `probability` | probability that a line is transformed |
| `vertical_scale`, `horizontal_scale` | maximum scale `x`, drawn log-uniformly from `[1/x, x]`; the horizontal one changes the line width |
| `shift` | maximum constant vertical shift |
| `wander`, `wander_length` | RMS and correlation length of a slowly varying vertical shift (wavy baselines) |
| `max_shift` | limit of the total vertical shift |
| `stretch`, `stretch_period`, `max_stretch` | RMS of the log local horizontal speed, its largest period, and the limit of the speed factor (uneven letter spacing) |
| `slant`, `max_slant` | standard deviation and limit of the slant, in columns per row |

Lengths are fractions of the line height. There is no rotation, because small angles move the ends of long lines
by many pixels.

- The line ends map onto the crop ends, so a line is never cut or extended. Vertical shift, zooming out and slant
  read the stored [margins](data-preparation.md#line-crops); beyond them, or without them, edge pixels repeat.
- Alignment spans are mapped along (exact at the baseline row). The crop transform no longer applies and is
  dropped.
- Widening is covered by `BatchLimits(width_factor=...)`; the trainer sets it. Narrowing can leave too few frames
  for CTC; such lines are [excluded and counted](models.md#ctc-loss-and-decoding).

## Pixel operations

Each operation has a `probability` per sample and a `range` for its strength, drawn uniformly. Values refer to
images in [0, 1] at model input height. They run in the order of the table.

| Key | Strength |
|---|---|
| `jpeg` | JPEG quality; applied in the loader workers, before resizing |
| `low_resolution` | downscale factor before upscaling back (steps of 0.05) |
| `blur` | Gaussian sigma in pixels |
| `motion_blur` | odd kernel size in pixels; random angle |
| `stroke` | < 0 thinner, > 0 bolder ink: a blend of the line with its 3×3 grey-level erosion or dilation |
| `contrast` | factor around the line's mean |
| `brightness` | offset |
| `gamma` | exponent |
| `tint` | gain per channel |
| `saturation` | colour saturation factor (0 = grey) |
| `grayscale` | blend towards the channel mean (1 = grey; the mean does not depend on BGR or RGB order) |
| `shading` | darkening at the dark end of a linear illumination ramp in a random direction |
| `binarize` | threshold, as a position between the line's background and ink levels (5th and 95th percentiles) |
| `quantize` | number of grey levels, spread between the line's background and ink levels |
| `invert` | light text on dark; the strength is unused |
| `noise` | Gaussian standard deviation |
| `speckle` | fraction of pixels set to black or white (salt and pepper) |

The presets do not use `stroke`, `saturation`, `grayscale`, `shading`, `binarize`, `quantize`, `invert` and
`speckle`; enable them explicitly, for example:

```yaml
augmentation:
  preset: printed
  pixel:
    stroke: {probability: 0.2}
    shading: {probability: 0.2}
    binarize: {probability: 0.03}
```

These operations draw from random generators of their own, so enabling them leaves the draws of the other
operations unchanged. Binarization and quantization take a sample's background and ink levels (5th and 95th
percentiles of its grey values) from its content columns, without margins, the gaps of a window and batch
padding; a sample whose two levels differ by less than about 10 grey levels (almost no ink) is left unchanged.

Operations are drawn independently; nothing checks that the combined result still shows the text
([measurements](experiments/2026_12_31_line_quality_and_degradation_on_bmod.md)).

Batch padding does not leak into filters or the contrast mean, and is zero again afterwards.

### Presets and stored runs

A resolved config (a run's `config.yaml`, the output of `config show`) lists every value and marks the preset as
applied (`augmentation.preset_applied: true`), so the preset does not fill in values again: an operation added to
a preset later stays off when a run is resumed or started again with `-c runs/<name>/config.yaml`. Checkpoints and
bundles are read the same way. Config files written before the marker existed get the preset's new values when
used with `-c`, though not on `--resume`.

## Reproducibility and cost

Draws are seeded from the run seed, the line IDs of the batch, its position in the batch stream and the stage. They
do not depend on the number of workers, continue on resume, and differ when the same batch recurs. Noise is drawn
on the device, so results are reproducible on the same device type.

One CPU core augments about 1,300 lines/s ([measurements](experiments/2026_12_24_augmentation_cost.md)).
