# Augmentation

Training-time augmentation, configured by the `augmentation` section. Validation, evaluation and inference never
augment. The text never changes.

| Stage | Where | What |
|---|---|---|
| per record | loader workers, `RecordAugmenter` in `LineCollator` | geometry, then JPEG |
| per batch | training device, `PixelAugmenter` in `model_input` | low resolution, blur, motion blur, contrast, brightness, gamma, tint, noise |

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
images in [0, 1] at model input height.

| Key | Strength |
|---|---|
| `low_resolution` | downscale factor before upscaling back (steps of 0.05) |
| `blur` | Gaussian sigma in pixels |
| `motion_blur` | odd kernel size in pixels; random angle |
| `contrast` | factor around the line's mean |
| `brightness` | offset |
| `gamma` | exponent |
| `tint` | gain per channel |
| `noise` | Gaussian standard deviation |
| `jpeg` | JPEG quality; applied in the workers, before resizing |

Batch padding does not leak into filters or the contrast mean, and is zero again afterwards.

## Reproducibility and cost

Draws are seeded from the run seed, the line IDs of the batch, its position in the batch stream and the stage. They
do not depend on the number of workers, continue on resume, and differ when the same batch recurs. Noise is drawn
on the device, so results are reproducible on the same device type.

One CPU core augments about 1,300 lines/s ([measurements](experiments/2026_12_24_augmentation_cost.md)).
