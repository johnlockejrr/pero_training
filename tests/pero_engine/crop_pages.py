"""Crop the text lines of PAGE XML pages with PERO OCR's own line cropper (run with the Python of a
pero-ocr install).

    python crop_pages.py LINE_HEIGHT LINE_SCALE INTERP output.npz PAGE.xml IMAGE [PAGE.xml IMAGE ...]

``LINE_HEIGHT``, ``LINE_SCALE`` and ``INTERP`` are the ``[LINE_CROPPER]`` settings of a PERO page-parser
config. The crops are produced exactly as ``pero_ocr.document_ocr.page_parser.LineCropper`` does (the
page's lines, ``EngineLineCropper.crop`` with the line's baseline and heights) and stored as uint8 BGR
``<page>/<line_id>`` entries. Standalone: imports only pero_ocr, numpy and cv2, not pero_training.
"""

import sys

import cv2
import numpy as np
from pero_ocr.core.crop_engine import EngineLineCropper
from pero_ocr.core.layout import PageLayout


def main() -> None:
    height, scale, poly, output = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    cropper = EngineLineCropper(line_height=height, poly=poly, scale=scale)
    crops = {}
    pairs = sys.argv[5:]
    for xml, image_path in zip(pairs[0::2], pairs[1::2], strict=True):
        layout = PageLayout(file=xml)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        for line in layout.lines_iterator():
            if line.baseline is None or line.heights is None:
                continue
            crops[f"{layout.id}/{line.id}"] = cropper.crop(image, line.baseline, line.heights)
    np.savez(output, **crops)


if __name__ == "__main__":
    main()
