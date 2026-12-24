"""Per-record augmentation in the loader workers: geometry (:class:`GeometryAugmenter`), then JPEG
compression with OpenCV (libjpeg). JPEG runs here rather than on the device because a JPEG codec on the
GPU has a large fixed cost per call, while libjpeg takes well under a millisecond per line."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from pero_training.augment.geometry import GeometryAugmenter
from pero_training.config import AugmentationConfig
from pero_training.contracts import LineRecord


class RecordAugmenter:
    """``augment(record, rng) -> record`` for :class:`~pero_training.data.batching.LineCollator`."""

    def __init__(self, config: AugmentationConfig) -> None:
        self.geometry = GeometryAugmenter(config.geometry)
        self.jpeg = config.pixel.jpeg

    def __call__(self, record: LineRecord, rng: np.random.Generator) -> LineRecord:
        record = self.geometry(record, rng)
        if self.jpeg.probability > 0 and rng.random() < self.jpeg.probability:
            quality = round(rng.uniform(*self.jpeg.range))
            ok, encoded = cv2.imencode(".jpg", record.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:  # margins, geometry and alignment stay valid: only pixel values change
                decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                record = dataclasses.replace(record, image=np.ascontiguousarray(decoded))
        return record
