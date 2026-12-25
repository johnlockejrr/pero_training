"""Run line crops through an unmodified PERO OCR line engine (run with the Python of a pero-ocr install).

    python run_engine.py ocr_engine.json lines.npz result.npz [--single] [--device cuda] [--no-tf32]
        [--transformer]

``lines.npz`` holds ``line_<n>`` uint8 BGR crops; ``result.npz`` receives ``transcripts`` (JSON) and dense
``logits_<n>`` as returned by the engine's ``process_lines``: ``[frames, characters + 1]`` for the CTC
engine (``PytorchEngineLineOCR``), ``[tokens, characters + 2]`` for the Transformer engine
(``TransformerEngineLineOCR``, selected by ``--transformer`` as the page parser's ``[OCR] METHOD =
pytorch_ocr-transformer`` selects it; both with the batch size PERO's PageOCR uses). With
``--single`` every line is processed by its own call (no batching across lines); ``--device`` selects
the torch device (default cpu; on cuda the engine loads the checkpoint itself instead of ``.cpu``).
``--no-tf32`` disables TF32 (cuDNN uses it for float32 convolutions by default), for tight logit
comparisons. Standalone: it imports only pero_ocr, numpy and torch, not pero_training.
"""

import json
import sys

import numpy as np
import pero_ocr
import torch
from pero_ocr.ocr_engine.pytorch_ocr_engine import PytorchEngineLineOCR
from pero_ocr.ocr_engine.transformer_ocr_engine import TransformerEngineLineOCR


def main() -> None:
    engine_path, lines_path, output_path = sys.argv[1:4]
    options = sys.argv[4:]
    single = "--single" in options
    device = options[options.index("--device") + 1] if "--device" in options else "cpu"
    if "--no-tf32" in options:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    data = np.load(lines_path)
    lines = [data[f"line_{n}"] for n in range(len(data.files))]
    engine_class = TransformerEngineLineOCR if "--transformer" in options else PytorchEngineLineOCR
    engine = engine_class(engine_path, torch.device(device))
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
