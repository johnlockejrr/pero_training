"""Training orchestration: one explicit step loop on Lightning Fabric. See docs/training.md."""

from pero_training.training.step import (
    CtcObjective,
    ObjectiveOutput,
    SequenceObjective,
    StepResult,
    build_objective,
    learning_rate,
    optimizer_step,
)
from pero_training.training.trainer import (
    Trainer,
    TrainingError,
    TrainingState,
    finish_distributed,
    make_fabric,
)

__all__ = [
    "CtcObjective",
    "ObjectiveOutput",
    "SequenceObjective",
    "StepResult",
    "Trainer",
    "TrainingError",
    "TrainingState",
    "build_objective",
    "finish_distributed",
    "learning_rate",
    "make_fabric",
    "optimizer_step",
]
