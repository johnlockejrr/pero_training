from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pero_training.cli import main
from pero_training.contracts import LineBatch
from pero_training.data.batching import BatchLimits
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.evaluation import (
    EditCounts,
    Evaluation,
    EvaluationSettings,
    LineScore,
    Prediction,
    Totals,
    aligned_errors,
    evaluate_predictions,
    evaluate_recognizer,
    evaluation_text,
    gather,
    summarize,
)
from pero_training.evaluation.metrics import edit_counts
from pero_training.evaluation.report import compare, read_predictions, worst_lines, write_results
from pero_training.testing.datasets import synthetic_units
from pero_training.text.normalization import NormalizationPolicy

NFC = NormalizationPolicy.NFC


@pytest.fixture
def dataset(tmp_path: Path) -> LineDataset:
    writer = ShardedLmdbWriter(tmp_path / "ds", "png")
    write_units(synthetic_units(), writer)
    writer.close({})
    return LineDataset(tmp_path / "ds")


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        ("kitten", "sitting", (2, 0, 1, 6)),
        ("abc", "abc", (0, 0, 0, 3)),
        ("abc", "", (0, 3, 0, 3)),
        ("", "ab", (0, 0, 2, 0)),
        ("", "", (0, 0, 0, 0)),
        ("abcd", "acd", (0, 1, 0, 4)),
    ],
)
def test_character_edit_counts(reference: str, prediction: str, expected: tuple[int, ...]) -> None:
    assert edit_counts(reference, prediction) == EditCounts(*expected)


def test_word_counts_and_exactness() -> None:
    score = LineScore.compare("the quick fox", "the quack fox jumps")
    assert score.words == EditCounts(1, 0, 1, 3)
    assert score.characters.errors == 7  # i→a and " jumps" inserted
    assert not score.exact and LineScore.compare("a b", "a b").exact


def test_evaluation_text_normalizes_whitespace_and_unicode() -> None:
    decomposed = "Pr\u030cistoupil  k\tna\u0301m "
    assert evaluation_text(decomposed, NFC) == "Přistoupil k nám"
    assert evaluation_text(decomposed, NormalizationPolicy.IDENTITY) == "Pr\u030cistoupil k na\u0301m"
    assert evaluation_text("ﬁne Straße", NFC, "relaxed") == "fine strasse"
    assert evaluation_text("ﬁne", NFC) == "ﬁne"  # the diplomatic text keeps ligatures
    with pytest.raises(ValueError, match="variant"):
        evaluation_text("a", NFC, "fuzzy")


def test_micro_averaging_and_empty_references() -> None:
    scores = [
        LineScore.compare("abcd", "abce"),  # 1 / 4
        LineScore.compare("ab", "ab"),  # 0 / 2
        LineScore.compare("", "xyz"),  # 3 insertions, no reference
    ]
    metrics = Totals.of(scores).metrics()
    assert metrics["cer"] == pytest.approx(4 / 6)  # not the mean of line rates
    assert metrics["lines"] == 3 and metrics["exact_lines"] == 1 and metrics["empty_references"] == 1
    assert metrics["characters"] == {
        "errors": 4,
        "substitutions": 1,
        "deletions": 0,
        "insertions": 3,
        "reference": 6,
    }
    assert Totals.of([LineScore.compare("", "")]).metrics()["cer"] is None  # undefined, not 0
    assert Totals().metrics()["line_accuracy"] is None


def test_aligned_errors() -> None:
    assert aligned_errors("same", "same") == ""
    assert aligned_errors("the quick brown fox", "the quack brown fox") == "… qu[i→a]ck …"
    assert aligned_errors("abc", "abxc") == "ab[→x]c"
    assert aligned_errors("abc", "") == "[abc→]"


class _Echo:
    """Recognizes each line as its reference, except lines whose ID ends with ``/l1`` (one character
    lost); records batch sizes."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
        assert batch.images.dtype.is_floating_point
        self.sizes.append(batch.batch_size)
        return [
            Prediction(text[1:] if line.endswith("/l1") else text, 0.9)
            for line, text in zip(batch.sample_ids, batch.texts, strict=True)
        ]


def test_recognizer_evaluation_end_to_end(dataset: LineDataset, tmp_path: Path) -> None:
    samples = np.arange(len(dataset))
    settings = EvaluationSettings(NFC, ("diplomatic", "relaxed"))
    limits = BatchLimits(line_height=16, max_pixels=16 * 200)
    recognizer = _Echo()
    evaluation = gather(evaluate_recognizer(dataset, recognizer, samples, limits, settings=settings))
    assert [line.sample for line in evaluation.lines] == list(range(len(dataset)))
    assert len(set(recognizer.sizes)) > 1  # mixed batch sizes
    summary = summarize(evaluation, settings)
    overall = summary["metrics"]["diplomatic"]["overall"]
    references = [dataset.metadata(i)["text"] for i in samples]
    lost = sum(dataset.metadata(i)["line_id"].endswith("/l1") for i in samples)
    assert overall["characters"]["deletions"] == lost
    assert overall["characters"]["reference"] == sum(len(t) for t in references)
    assert overall["exact_lines"] == len(dataset) - lost
    assert set(summary["metrics"]["diplomatic"]["sources"]) == {"a", "b"}
    by_source = summary["metrics"]["diplomatic"]["sources"]
    assert sum(s["lines"] for s in by_source.values()) == len(dataset)
    assert summary["excluded"] == {"too_large": 0} and summary["timing"]["lines"] == len(dataset)

    write_results(tmp_path / "eval", summary, evaluation, settings)
    lines = [json.loads(x) for x in (tmp_path / "eval" / "lines.jsonl").read_text().splitlines()]
    assert len(lines) == len(dataset) and lines[1]["confidence"] == 0.9
    assert lines[1]["diplomatic"]["characters"] == [1, len(references[1])] and lines[1]["aligned"]
    assert json.loads((tmp_path / "eval" / "metrics.json").read_text())["evaluated"] == len(dataset)

    again = gather(evaluate_recognizer(dataset, _Echo(), samples, limits, settings=settings))
    first, second = summarize(again, settings), summary
    assert first["metrics"] == second["metrics"] and first["fingerprint"] == second["fingerprint"]


def test_fingerprint_covers_references(dataset: LineDataset) -> None:
    samples = np.arange(len(dataset))
    predictions = {dataset.metadata(i)["line_id"]: Prediction("x") for i in samples}
    original = summarize(evaluate_predictions(dataset, predictions, samples), EvaluationSettings())
    edited = evaluate_predictions(dataset, predictions, samples)
    edited.lines[0] = replace(edited.lines[0], reference=edited.lines[0].reference + "y")
    changed = summarize(edited, EvaluationSettings())
    assert changed["fingerprint"] != original["fingerprint"]
    assert not compare(original, changed)["comparable"]


def test_predictions_are_validated() -> None:
    assert Prediction("a", np.float32(0.25)).confidence == 0.25
    assert type(Prediction("a", np.float32(0.25)).confidence) is float
    for confidence in ("hi", 7, True, -0.1):
        with pytest.raises(ValueError, match="confidence"):
            Prediction("a", confidence)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="string"):
        Prediction(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unicode"):
        Prediction("\ud800")
    with pytest.raises(ValueError, match="diplomatic"):
        EvaluationSettings(variants=("relaxed",))


def test_numpy_confidence_survives_writing(dataset: LineDataset, tmp_path: Path) -> None:
    class NumpyConfidence(_Echo):
        def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
            return [Prediction(t, np.float32(0.5)) for t in batch.texts]

    limits = BatchLimits(line_height=16, max_pixels=16 * 200)
    evaluation = gather(evaluate_recognizer(dataset, NumpyConfidence(), np.arange(3), limits))
    settings = EvaluationSettings()
    write_results(tmp_path / "out", summarize(evaluation, settings), evaluation, settings)
    assert json.loads((tmp_path / "out" / "lines.jsonl").read_text().splitlines()[0])["confidence"] == 0.5


def test_a_missing_prediction_is_never_exact(dataset: LineDataset) -> None:
    from pero_training.evaluation.evaluator import score_line

    line = score_line(0, "x", None, "", Prediction(""), EvaluationSettings(), missing=True)
    assert not line.scores["diplomatic"].exact


def test_too_large_lines_are_excluded_and_counted(dataset: LineDataset) -> None:
    samples = np.arange(len(dataset))
    limits = BatchLimits(line_height=16, max_pixels=16 * 40)
    evaluation = evaluate_recognizer(dataset, _Echo(), samples, limits, conditions={"lines": -1})
    assert evaluation.timing["lines"] == len(evaluation.lines)  # conditions cannot replace measurements
    assert evaluation.timing["conditions"] == {"lines": -1}
    excluded = evaluation.excluded["too_large"]
    assert 0 < excluded < len(dataset) and len(evaluation.lines) + excluded == len(dataset)


def test_ranks_cover_each_sample_once(dataset: LineDataset) -> None:
    samples = np.arange(len(dataset))
    limits = BatchLimits(line_height=16, max_pixels=16 * 200)
    parts = [evaluate_recognizer(dataset, _Echo(), samples, limits, rank=r, world_size=4) for r in range(4)]
    merged = [line.sample for part in parts for line in part.lines]
    assert sorted(merged) == list(range(len(dataset)))
    # Duplicated lines (as from a padded distributed sampler) count once after gathering.
    duplicated = Evaluation(parts[0].lines + parts[0].lines[:2])
    assert len(gather(duplicated).lines) == len(parts[0].lines)


def test_predictions_file_evaluation_and_comparison(dataset: LineDataset, tmp_path: Path) -> None:
    rows = [dataset.metadata(i) for i in range(len(dataset))]
    good = tmp_path / "good.jsonl"
    good.write_text("".join(json.dumps({"line_id": r["line_id"], "text": r["text"]}) + "\n" for r in rows))
    worse = tmp_path / "worse.jsonl"
    worse.write_text(
        "".join(json.dumps({"line_id": r["line_id"], "text": r["text"] + "!"}) + "\n" for r in rows[1:])
        + json.dumps({"line_id": "unknown", "text": "x"})
        + "\n"
    )
    settings = EvaluationSettings()
    predictions = read_predictions(worse)
    evaluation = evaluate_predictions(dataset, predictions, np.arange(len(dataset)), settings)
    summary = summarize(evaluation, settings)
    assert summary["missing_predictions"] == 1 and summary["unused_predictions"] == 1
    assert evaluation.lines[0].missing and evaluation.lines[0].scores["diplomatic"].characters.deletions
    assert worst_lines(evaluation, 3)[0].sample == 0

    output = tmp_path / "out"
    for name, path in (("good", good), ("worse", worse)):
        options = ["-o", "evaluation.examples=3", "-o", "preprocessing.line_height=16"]
        code = main(
            [
                "evaluate",
                "predictions",
                str(dataset.path),
                str(path),
                "--output",
                str(output / name),
                *options,
            ]
        )
        assert code == 0
    assert (output / "worse" / "examples.png").exists()
    good_metrics = json.loads((output / "good" / "metrics.json").read_text())
    assert good_metrics["metrics"]["diplomatic"]["overall"]["cer"] == 0.0
    result = compare(good_metrics, json.loads((output / "worse" / "metrics.json").read_text()))
    assert result["comparable"] and result["overall"]["cer"]["difference"] > 0
    empty = {**good_metrics, "evaluated": 0}
    assert not compare(empty, empty)["comparable"]
    assert set(result["sources"]) == {"a", "b"}
    assert main(["evaluate", "compare", str(output / "good"), str(output / "worse")]) == 0

    val = output / "val"
    split_args = ["--output", str(val), "--split", "val", "-o", "evaluation.examples=0"]
    assert main(["evaluate", "predictions", str(dataset.path), str(good), *split_args]) == 0
    assert main(["evaluate", "compare", str(output / "good"), str(val)]) == 1  # different lines


def test_malformed_prediction_files_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"line_id": "a", "text": "x"}\n{"line_id": "a", "text": "y"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(path)
    path.write_text('{"text": "x"}\n')
    with pytest.raises(ValueError, match=":1: expected"):
        read_predictions(path)
    for entry in ('{"line_id": "a", "text": null}', '{"line_id": "a", "text": 3}'):
        path.write_text(entry + "\n")
        with pytest.raises(ValueError, match=":1: prediction text must be a string"):
            read_predictions(path)
    path.write_text('{"line_id": "a", "text": "x", "confidence": "hi"}\n')
    with pytest.raises(ValueError, match=":1: confidence"):
        read_predictions(path)


def test_cli_rejects_bad_inputs(
    dataset: LineDataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions = tmp_path / "p.jsonl"
    predictions.write_text('{"line_id": "a", "text": "x"}\n')
    base = ["evaluate", "predictions", str(dataset.path)]
    assert main([*base, str(predictions), "--output", str(tmp_path / "o"), "--split", "tset"]) == 2
    assert "unknown split" in capsys.readouterr().err
    assert main([*base, str(tmp_path), "--output", str(tmp_path / "o")]) == 2  # a directory
    assert main([*base, str(predictions), "--output", str(tmp_path / "o"), "--font", "missing.ttf"]) == 2
    assert "font" in capsys.readouterr().err and not (tmp_path / "o").exists()


def _distributed_rank(rank: int, world_size: int, init: str, path: str, output: str) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world_size)
    try:
        dataset = LineDataset(path)
        limits = BatchLimits(line_height=16, max_pixels=16 * 200)
        local = evaluate_recognizer(
            dataset, _Echo(), np.arange(len(dataset)), limits, rank=rank, world_size=world_size
        )
        summary = summarize(gather(local), EvaluationSettings())
        Path(output, f"{rank}.json").write_text(json.dumps(summary["metrics"]))
    finally:
        dist.destroy_process_group()


def test_distributed_gather_counts_each_sample_once(dataset: LineDataset, tmp_path: Path) -> None:
    import torch.multiprocessing as mp

    init = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(_distributed_rank, args=(3, init, str(dataset.path), str(tmp_path)), nprocs=3)
    limits = BatchLimits(line_height=16, max_pixels=16 * 200)
    single = summarize(
        gather(evaluate_recognizer(dataset, _Echo(), np.arange(len(dataset)), limits)), EvaluationSettings()
    )
    for rank in range(3):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == single["metrics"]
