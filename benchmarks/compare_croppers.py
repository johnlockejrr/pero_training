"""Compare our line cropper with PERO OCR's on real pages: geometry, pixels and OCR results.

    uv run python benchmarks/compare_croppers.py --pero-python /path/to/pero-env/bin/python \\
        --pages page_xml/ --images images/ [--page-list pages.txt] \\
        --engine universal/ocr_engine.json --engine export/ocr_engine.json --output comparison.json

Both croppers get the same PAGE XML lines (baselines and ``heights_v2``) and settings: PERO's
``[LINE_CROPPER]`` ``LINE_HEIGHT``/``LINE_SCALE``/``INTERP`` and our ``crop.height``/``crop.vertical_scale``
(``line_height`` mode, no margins). PERO's crops come from ``tests/pero_engine/crop_pages.py`` and each
engine's transcripts from ``tests/pero_engine/run_engine.py``, both run by the unmodified pero-ocr in its
own environment. Reports width differences, the mean absolute pixel difference over the common width, and
the CER of every engine on both crop sets (diplomatic, NFC). Results:
docs/experiments/2026_12_25_line_cropper_comparison.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pero_training.config import CropConfig
from pero_training.evaluation.metrics import edit_counts, evaluation_text
from pero_training.prepare.cropper import CROPPER_NAME, CropError, LineCropper
from pero_training.prepare.page_xml import parse_page_xml
from pero_training.text.normalization import NormalizationPolicy

ENGINE_DIR = Path(__file__).resolve().parent.parent / "tests" / "pero_engine"


def _cer(references: list[str], predictions: list[str]) -> float:
    errors = length = 0
    for reference, prediction in zip(references, predictions, strict=True):
        reference = evaluation_text(reference, NormalizationPolicy.NFC)
        counts = edit_counts(reference, evaluation_text(prediction, NormalizationPolicy.NFC))
        errors += counts.errors
        length += counts.reference
    return errors / max(length, 1)


def _transcribe(pero_python: str, engine: str, crops: list[np.ndarray], work: Path, device: str) -> list[str]:
    np.savez(work / "lines.npz", **{f"line_{n}": crop for n, crop in enumerate(crops)})
    command = [pero_python, "-I", str(ENGINE_DIR / "run_engine.py"), engine, str(work / "lines.npz")]
    subprocess.run([*command, str(work / "out.npz"), "--device", device], check=True, capture_output=True)
    return list(json.loads(str(np.load(work / "out.npz")["transcripts"]))["transcripts"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pero-python", required=True, help="the Python of a pero-ocr install")
    parser.add_argument("--pages", required=True, help="directory of PAGE XML files")
    parser.add_argument("--images", required=True, help="directory of page images (same stem)")
    parser.add_argument("--page-list", help="file with page stems to use (default: all)")
    parser.add_argument("--engine", action="append", default=[], help="ocr_engine.json to transcribe with")
    parser.add_argument("--line-height", type=int, default=48)
    parser.add_argument("--scale", type=float, default=1.15, help="LINE_SCALE = crop.vertical_scale")
    parser.add_argument("--interp", type=int, action="append", help="PERO INTERP values (default: 0 and 2)")
    parser.add_argument("--device", default="cpu", help="device of the PERO engines")
    parser.add_argument("--output", required=True, help="JSON report")
    args = parser.parse_args()

    stems = (
        Path(args.page_list).read_text().split()
        if args.page_list
        else sorted(p.stem for p in Path(args.pages).glob("*.xml"))
    )
    images = {stem: next(Path(args.images).glob(f"{stem}.*")) for stem in stems}
    cropper = LineCropper(CropConfig(height=args.line_height, vertical_scale=args.scale))
    ours: dict[str, np.ndarray] = {}
    texts: dict[str, str] = {}
    for stem in stems:
        page = parse_page_xml(Path(args.pages) / f"{stem}.xml")
        image = cv2.imread(str(images[stem]), cv2.IMREAD_COLOR)
        for line in page.lines:
            if line.heights is None or line.baseline is None or not line.text:
                continue  # PERO crops only lines with heights; empty references are not scored
            try:
                ours[f"{stem}/{line.line_id}"] = cropper.crop(image, line).image
            except CropError:
                continue
            texts[f"{stem}/{line.line_id}"] = line.text

    report: dict[str, object] = {
        "pages": len(stems),
        "our_cropper": CROPPER_NAME,
        "line_height": args.line_height,
        "scale": args.scale,
        "pero": {},
    }
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for interp in args.interp or [0, 2]:
            pairs = [str(x) for stem in stems for x in (Path(args.pages) / f"{stem}.xml", images[stem])]
            command = [args.pero_python, "-I", str(ENGINE_DIR / "crop_pages.py"), str(args.line_height)]
            command += [str(args.scale), str(interp), str(work / "pero.npz"), *pairs]
            subprocess.run(command, check=True, capture_output=True)
            stored = np.load(work / "pero.npz")
            # PERO names lines by the page's PAGE id and the line id; ours by file stem and line id.
            pero = {}
            for key in stored.files:
                page_id, line_id = key.split("/", 1)
                match = [stem for stem in stems if stem == page_id or stem.endswith(page_id)]
                if len(match) == 1:
                    pero[f"{match[0]}/{line_id}"] = stored[key]
            keys = sorted(set(ours) & set(pero))
            width_ours = np.array([ours[k].shape[1] for k in keys])
            width_pero = np.array([pero[k].shape[1] for k in keys])
            difference = []
            for k in keys:
                w = min(ours[k].shape[1], pero[k].shape[1])
                difference.append(np.abs(ours[k][:, :w].astype(np.int16) - pero[k][:, :w]).mean())
            result: dict[str, object] = {
                "lines": len(keys),
                "width_difference_px": {
                    "mean": float((width_ours - width_pero).mean()),
                    "mean_abs": float(np.abs(width_ours - width_pero).mean()),
                    "max_abs": int(np.abs(width_ours - width_pero).max()),
                    "relative_mean_abs": float((np.abs(width_ours - width_pero) / width_pero).mean()),
                },
                "mean_abs_pixel_difference": {
                    "median": float(np.median(difference)),
                    "mean": float(np.mean(difference)),
                },
                "cer": {},
            }
            references = [texts[k] for k in keys]
            for engine in args.engine:
                name = Path(engine).parent.name
                cer = {
                    crops: _cer(
                        references,
                        _transcribe(args.pero_python, engine, [source[k] for k in keys], work, args.device),
                    )
                    for crops, source in (("pero_crops", pero), ("our_crops", ours))
                }
                result["cer"][name] = cer  # type: ignore[index]
            report["pero"][f"interp_{interp}"] = result  # type: ignore[index]
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
