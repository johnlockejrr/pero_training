"""OCR evaluation shared by all model families: metrics, the evaluator and reports. See
docs/evaluation.md."""

from pero_training.evaluation.evaluator import (
    Evaluation,
    EvaluationSettings,
    LineResult,
    Prediction,
    Recognizer,
    evaluate_predictions,
    evaluate_recognizer,
    gather,
    summarize,
)
from pero_training.evaluation.metrics import EditCounts, LineScore, Totals, aligned_errors, evaluation_text

__all__ = [
    "EditCounts",
    "Evaluation",
    "EvaluationSettings",
    "LineResult",
    "LineScore",
    "Prediction",
    "Recognizer",
    "Totals",
    "aligned_errors",
    "evaluate_predictions",
    "evaluate_recognizer",
    "evaluation_text",
    "gather",
    "summarize",
]
