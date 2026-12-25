# Evaluation

`pero_training.evaluation` scores OCR output against the references of a prepared dataset. All model
families use it: a model is evaluated through a **recognizer**, not through the trainer, and
precomputed predictions (e.g. from PERO OCR) go through the same scoring.

## What is compared

**Evaluation text.** Reference and prediction are normalized with `text.normalization` (NFC by default,
see [text](design/text.md)); whitespace runs become one space and both ends are stripped. This is the
**diplomatic** variant: characters are kept as transcribed, including case, ligatures and punctuation.
With `evaluation.relaxed: true`, a **relaxed** variant is reported too: NFKC and case folding on top
(`ﬁne Straße` → `fine strasse`). Datasets store raw transcriptions; nothing else is changed.

**Units.** Characters are Unicode code points of the evaluation text, spaces included (NFC composes
`e` + combining acute into one code point). Words are the whitespace-separated tokens.

**Edit counts.** Substitutions, deletions and insertions of a minimal Levenshtein alignment of the
reference to the prediction (`rapidfuzz`). Where several minimal alignments exist, the split between
the three kinds may depend on the alignment chosen; their sum does not.

**Rates.** CER and WER are micro-averaged: summed errors over summed reference characters (words), not
the mean of line rates. Line accuracy is the share of lines whose evaluation texts are equal.

**Empty references.** A line with an empty reference adds its insertions to the errors and nothing to
the denominator; it is counted in `empty_references`. A rate whose denominator is 0 is `null`, not 0.

## Recognizers

A recognizer is a callable `LineBatch -> Sequence[Prediction]`. It receives model input (float images on
the device, see [contracts](design/contracts.md)) and returns one `Prediction(text, confidence=None)` per
sample, decoded deterministically (e.g. CTC greedy decoding, or beam search with fixed settings). Model
families provide recognizers for their checkpoints; precision (autocast) is the recognizer's business.

```python
from pero_training.evaluation import EvaluationSettings, evaluate_recognizer, gather, summarize

settings = EvaluationSettings(policy, ("diplomatic",))
evaluation = gather(
    evaluate_recognizer(
        dataset,
        recognizer,
        samples,
        limits,
        device="cuda",
        settings=settings,
        rank=rank,
        world_size=world_size,
        conditions={"checkpoint": path, "precision": "bf16"},
    )
)
summary = summarize(evaluation, settings)
```

`samples` are the evaluated lines, typically the held-out split (`val`/`test`, assigned per document or
page during [data preparation](data-preparation.md)). Lines are batched without augmentation and in a
fixed order. A line that does not fit the batch limits alone is excluded and counted in
`excluded.too_large`. A prediction's `confidence`, if given, must lie in [0, 1] (NumPy and torch scalars
are converted to floats); its text must be a valid Unicode string. The diplomatic variant is always
reported.

**DDP.** Each rank evaluates a contiguous, disjoint part of the samples (`evaluation_samples`, no
padding); `gather` collects the lines of all ranks and keeps each sample once, so a padded distributed
sampler would not count duplicates either. Every rank gets the same summary.

**Throughput.** `timing` reports the device, batch limits, workers, the time spent in the recognizer
(synchronized on CUDA), lines and characters per second, and the CUDA peak memory; `timing.conditions`
holds what the caller passes as `conditions` (what the recognizer does not report itself). Under DDP, `timing.ranks` lists each rank's timing.

## Result files

`report.write_results(directory, summary, evaluation, settings)` writes:

- `metrics.json`: normalization, variants, evaluated and excluded counts, a `fingerprint` of the
  evaluated lines (their IDs and raw references), and per variant the `overall` metrics and the metrics of each `source` (`cer`, `wer`,
  `line_accuracy`, `exact_lines`, `empty_references`, character and word `errors`, `substitutions`,
  `deletions`, `insertions` and `reference` lengths), plus `timing`.
- `lines.jsonl`: per line the sample, line ID, source, raw reference and prediction, confidence, per
  variant `characters` and `words` as `[errors, reference length]` and `exact`, and `aligned`: the
  differences in the diplomatic text, e.g. `… qu[i→a]ck …`.
- `examples.png` (CLI, `evaluation.examples` lines): the lines with the most character errors, each
  crop with its reference, prediction and aligned differences.

Results are plain files; no service is needed. (Experiment tracking is part of the training
orchestration.)

## Command line

```bash
# Score precomputed predictions: JSONL objects {"line_id": ..., "text": ..., "confidence": ...}
pero-training evaluate predictions DATASET predictions.jsonl --output runs/eval-a --split test \
    [-c config.yaml] [-o evaluation.relaxed=true]
# Evaluate a model (model, preprocessing and normalization come from the checkpoint or bundle; an
# exported PERO engine, ocr_engine.json, runs in the engine's input layout). --preset selects native
# inference or the PERO engine's layout with or without its width cap; see docs/export.md.
pero-training evaluate model model.pt DATASET --output runs/eval-m --split test [--precision bf16] \
    [--preset native|pero-0.8.0|pero-unbounded] [--device cuda] [--max-pixels 2000000] [--workers 2]
# Compare two evaluations (second − first); exit code 1 unless they used the same lines and normalization
pero-training evaluate compare runs/eval-a runs/eval-b [--variant relaxed]
```

A line without a prediction is scored as an empty prediction, never as exact (even for an empty
reference), and counted in `missing_predictions`; predictions of other lines are counted in
`unused_predictions`. Duplicate line IDs, non-string texts and invalid confidences are errors that name
the file line. Unknown `--split` names and an empty selection are errors.

`evaluate model` fails when no selected line fits the batch limits (`--max-pixels`); an evaluation of no
lines is never comparable. (Under DDP a rank may evaluate no lines; only the gathered total matters.)

Two evaluations are comparable when their `fingerprint`s (a hash of the evaluated line IDs together
with their raw references, so a dataset prepared again with corrected transcriptions is not comparable)
and normalizations are equal; `evaluate compare` reports differences of the `overall` metrics and of
each source's metrics (`sources`).
