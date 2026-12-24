"""Training-time augmentation: geometric (per line, CPU, in the loader workers) and pixel-level (per
batch, on the training device). See docs/augmentation.md."""

from pero_training.augment.geometry import GeometryAugmenter, LineGeometry, apply_geometry
from pero_training.augment.pixel import PixelAugmenter, model_input
from pero_training.augment.record import RecordAugmenter
from pero_training.data.batching import batch_seed

__all__ = [
    "GeometryAugmenter",
    "LineGeometry",
    "PixelAugmenter",
    "RecordAugmenter",
    "apply_geometry",
    "batch_seed",
    "model_input",
]
