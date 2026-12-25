"""Run line crops through an unmodified PERO OCR line engine (run with the Python of a pero-ocr install).

    python run_engine.py ocr_engine.json lines.npz result.npz [--single]

``lines.npz`` holds ``line_<n>`` uint8 BGR crops; ``result.npz`` receives ``transcripts`` (JSON) and dense
``logits_<n>`` ``[frames, characters + 1]`` as returned by ``PytorchEngineLineOCR.process_lines``. With
``--single`` every line is processed by its own call (no batching across lines). Standalone: it imports
only pero_ocr, numpy and torch, not pero_training.
"""

import json
import sys

import numpy as np
import pero_ocr
import torch
from pero_ocr.ocr_engine.pytorch_ocr_engine import PytorchEngineLineOCR


def main() -> None:
    engine_path, lines_path, output_path = sys.argv[1:4]
    single = "--single" in sys.argv[4:]
    data = np.load(lines_path)
    lines = [data[f"line_{n}"] for n in range(len(data.files))]
    engine = PytorchEngineLineOCR(engine_path, torch.device("cpu"))
    transcripts, logits = [], []
    groups = [[line] for line in lines] if single else [lines]
    for group in groups:
        texts, group_logits, _ = engine.process_lines(group, sparse_logits=False)
        transcripts.extend(texts)
        logits.extend(group_logits)
    version = getattr(pero_ocr, "__version__", None)
    if version is None:
        from importlib.metadata import version as package_version

        version = package_version("pero-ocr")
    np.savez(
        output_path,
        transcripts=json.dumps({"version": version, "transcripts": transcripts}),
        **{f"logits_{n}": np.asarray(value) for n, value in enumerate(logits)},
    )


if __name__ == "__main__":
    main()
