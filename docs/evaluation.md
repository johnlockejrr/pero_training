# Evaluation

`pero_training.evaluation` scores OCR output against the references of a prepared dataset, for models of this
package and for predictions from elsewhere.

```bash
# Evaluate a checkpoint, a bundle directory or an exported PERO engine (ocr_engine.json).
pero-training evaluate model model.pt DATASET --output runs/eval-m --split test [--precision bf16]

# Score precomputed predictions: JSONL objects {"line_id": ..., "text": ..., "confidence": ...}
pero-training evaluate predictions DATASET predictions.jsonl --output runs/eval-a --split test

# Evaluate a model on multi-line windows of an aligned dataset (docs/windows.md#evaluation)
pero-training evaluate windows model.pt DATASET --alignments ALIGNMENTS --output runs/eval-w --split test

# Compare two evaluations (second − first); exit code 1 if they are not comparable
pero-training evaluate compare runs/eval-a runs/eval-b [--variant relaxed]
```

`--preset` chooses between native inference and the PERO engine's input layout; see
[evaluation presets](export.md#evaluation-presets).

## Definitions

- **Evaluation text:** reference and prediction are normalized with `text.normalization`, whitespace runs become
  one space, and the ends are stripped. This is the `diplomatic` variant, always reported. With
  `evaluation.relaxed: true`, a `relaxed` variant adds NFKC and case folding (`ﬁne Straße` → `fine strasse`).
- **Characters** are code points, spaces included. **Words** are separated by whitespace.
- **CER and WER** are summed edit errors over summed reference lengths, not means of line rates. Line accuracy is
  the share of lines that match exactly.
- **Empty references** add their insertions to the errors and nothing to the denominator. A rate with denominator 0
  is `null`.
- **Missing predictions** count as empty and never as exact. Predictions of unknown lines are counted in
  `unused_predictions`; duplicate line IDs and invalid values are errors.
- **Too large lines**, which do not fit the batch limits alone, are excluded and counted. An evaluation without
  lines is an error.

Two evaluations are **comparable** if their normalization and `fingerprint` match. The fingerprint covers the line
IDs and raw references, so a dataset with corrected transcriptions is not comparable with the old one.

## Result files

| File | Content |
|---|---|
| `metrics.json` | settings, counts, `fingerprint`, metrics per variant (`overall` and per `source`), `timing`, and for models `inference` |
| `lines.jsonl` | per line: reference, prediction, confidence, errors, and `aligned` differences such as `qu[i→a]ck` |
| `examples.png` | the `evaluation.examples` lines with the most errors |

## In code

A **recognizer** is a callable `LineBatch -> Sequence[Prediction]` that decodes model input deterministically;
`Prediction` is a text and an optional confidence in [0, 1]. Model families provide recognizers, and the trainer
uses the same evaluator:

```python
settings = EvaluationSettings(policy, ("diplomatic",))
evaluation = gather(
    evaluate_recognizer(dataset, recognizer, samples, limits, device="cuda", settings=settings)
)
report.write_results(directory, summarize(evaluation, settings), evaluation, settings)
```

Under DDP, pass `rank` and `world_size`: each rank evaluates a disjoint part, and `gather` returns all lines, each
once, to every rank.
