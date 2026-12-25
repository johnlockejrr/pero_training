"""Offline alignment of transcriptions to line crops with CTC models (docs/alignment.md)."""

from pero_training.alignment.ctc import AlignmentSettings, CtcAligner, LineAlignment, text_units
from pero_training.alignment.frames import EngineFrames, ModelFrames, load_frames
from pero_training.alignment.run import align_dataset
from pero_training.alignment.viterbi import WILDCARD, AlignedPath, forced_align

__all__ = [
    "WILDCARD",
    "AlignedPath",
    "AlignmentSettings",
    "CtcAligner",
    "EngineFrames",
    "LineAlignment",
    "ModelFrames",
    "align_dataset",
    "forced_align",
    "load_frames",
    "text_units",
]
