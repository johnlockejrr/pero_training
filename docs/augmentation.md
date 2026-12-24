# Augmentation

Training-time augmentation, configured by the `augmentation` section. Validation, evaluation and
inference never augment: they see the plain crop, resized to `preprocessing.line_height`, exactly as an
exported model will. Augmentation never changes the text.

There are two stages:

| Stage | Where | What |
|---|---|---|
| per record | loader workers (CPU), `RecordAugmenter` in `LineCollator` | geometry, then JPEG |
| per batch | training device, `PixelAugmenter` after `model_input` | low resolution, blur, motion blur, contrast, brightness, gamma, tint, noise |

Batches cross from workers to the device as `uint8` (`LineCollator` output, pinned with
`line_loader(..., pin_memory=True)`). `model_input(batch, device, augmenter, seed)` converts them to float
in [0, 1] on the device, then applies pixel augmentation.

## Presets

`augmentation.preset` is `none` (default: everything off), `printed` or `handwriting`. A preset fills in
the values it defines; values set explicitly in the config take precedence. For example:

```yaml
augmentation:
  preset: handwriting
  geometry:
    slant: 0.1          # less slant than the preset
  pixel:
    jpeg: {probability: 0.0}
```

The resolved config (`pero-training config check`) lists every value, so a stored run does not depend
on the preset definitions. Since explicit values win, a config that uses a preset should set only the
keys it changes; `configs/base.yaml` therefore lists the augmentation values as comments. A preset whose
every value is set explicitly to something else has no effect, and loading such a config warns (e.g. a
full copy of the defaults with only the preset changed, or a resolved config whose preset was changed).

Strength ranges are checked against the meaningful bounds of each operation (e.g. `gamma` within
[0.05, 10], `jpeg` within [1, 100]).

The presets are conservative starting points, not tuned values. Check them on your data with
`data augment-preview` (below).

## Geometry

Geometric augmentation resamples a line as if the cropper had been given slightly different line
geometry (`pero_training/augment/geometry.py`; the field model comes from line_refinement). For a plain
crop of height `H` with its baseline at row `b` (from the crop transform; the middle row for imported
crops), output pixel `(u, v)` samples the stored image at

- `x = margin_columns + source_x[u] + slant · (b − v)`
- `y = margin_rows + b + (v − b − shift[u]) / vertical_scale`

| Key | Meaning |
|---|---|
| `probability` | probability that a line is transformed |
| `vertical_scale` | maximum vertical scale around the baseline; drawn log-uniformly from `[1/x, x]` |
| `horizontal_scale` | maximum horizontal scale; changes the line width (log-uniform) |
| `shift` | maximum constant vertical shift, fraction of the line height |
| `wander`, `wander_length` | RMS and correlation length (line heights) of a slowly wandering vertical shift: wavy or misfitted baselines |
| `max_shift` | limit of the total vertical shift, fraction of the line height |
| `stretch`, `stretch_period`, `max_stretch` | RMS of the log local horizontal speed, its largest period (line heights) and the limit of the local speed factor: uneven letter spacing |
| `slant`, `max_slant` | standard deviation and limit of the slant, in columns per row |

Lengths are fractions of the line height, so the same values suit any crop height. Rotation is
deliberately absent: even small angles move the ends of long lines by many pixels.

`source_x` maps the output ends onto the plain crop ends, so a line is never cut or extended
horizontally. Vertical shifts, zooming out and slant read the stored margins (see
[data preparation](data-preparation.md#line-geometry-and-crops)); beyond them the edge pixels are
repeated, so datasets without margins, including imported line crops, can be augmented too, with less
realistic edges. Margins of 0.25 (vertical) and 0.125 (horizontal) of the crop height are the initial
setting for experiments.

**Alignments.** Spans are mapped through `source_x`, exact at the baseline row (slant moves other rows),
so their text positions stay valid. The crop transform no longer describes the augmented image and is
dropped from the augmented record.

**Batch limits.** `horizontal_scale` makes lines wider than the index says. Set
`BatchLimits(width_factor=config.augmentation.geometry.width_factor)` so batches stay within their
limits; packing then reserves the widened width plus one column for rounding.

**Narrowing and CTC.** `horizontal_scale` also narrows lines (down to `1 / horizontal_scale`), leaving
fewer frames for the same text. The training loop must check CTC feasibility after augmentation (#6).

## Pixel operations

Each operation of `augmentation.pixel` has a `probability` (per sample) and a `range` from which its
strength is drawn uniformly; a partial entry such as `{probability: 0.3}` keeps the default range.

| Key | Strength | Applied |
|---|---|---|
| `low_resolution` | downscale factor before upscaling back (steps of 0.05) | device |
| `blur` | Gaussian sigma in pixels | device |
| `motion_blur` | kernel size in pixels (odd); random angle | device |
| `contrast` | factor around the line's mean | device |
| `brightness` | offset | device |
| `gamma` | exponent | device |
| `tint` | per-channel gain | device |
| `noise` | Gaussian standard deviation | device |
| `jpeg` | JPEG quality | workers (OpenCV), on the crop before resizing |

Values refer to images in [0, 1] at the model input height. Before each filter, batch padding is filled
with each line's last column, so blur does not smear black padding into the line end; contrast uses the
mean of the line's own pixels; padding is zero again afterwards.

JPEG runs in the workers because kornia's differentiable JPEG codec has a fixed cost of about 9 ms per
call on a GPU, while libjpeg takes well under a millisecond per line.

## Seeding

Random draws are seeded from the seed given to `LineCollator` (the run seed in training), the line IDs of
the batch, the batch's position in the batch stream and a stage number (`batch_seed`). `line_loader`
numbers the batches from the sampler's `start` and hands the number to the collator, which also stores
the seed of the device stage in `LineBatch.seed` for `model_input`. Batches and their positions are
deterministic given the sampler (see [datasets](datasets.md)), so augmentation does not depend on the
number of loader workers and is reproduced when a run resumes. A batch that recurs with the same lines
(common for single long lines) gets a new draw at each position. Pixel strengths are drawn on the CPU and
noise on the device, so results are reproducible on the same device type.

## Cost

Measured on Brno_HWR crops at 48 px with margins, one CPU core (OpenCV and torch single-threaded), and an
RTX 4090:

| | lines/s per core |
|---|---|
| reading and decoding records | ~2,800 |
| collation without augmentation | ~7,300 |
| collation with `printed` / `handwriting` geometry and JPEG | ~1,400 / ~1,300 |

Pixel augmentation with the `handwriting` preset takes about 4.4 ms per batch of 32 lines of 48 × 700 px
on the GPU. A GPU implementation of the geometry is possible if profiling of real training shows the
loader workers cannot keep up.

## Preview

```bash
pero-training data augment-preview DATASET --output preview.png -o augmentation.preset=handwriting \
    --lines 12 --variants 4 [--split train] [--seed 0] [--device cuda] [--font FILE]
```

writes a collage: for each of `--lines` random lines, its un-augmented model input (marked with a green
bar) and `--variants` augmented versions, each row followed by the transcription. Rows go through the
training path (`RecordAugmenter`, then `PixelAugmenter` on `--device`). The default font is the first
found of FreeSerif, FreeSans and DejaVuSans (Free* fonts also draw combining marks such as U+0364).
