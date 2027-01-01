"""Command-line interface: ``pero-training <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pero_training import __version__
from pero_training.config import Config, ConfigError, dump_config, load_config

if TYPE_CHECKING:
    import numpy as np

    from pero_training.data.lmdb import LineDataset
    from pero_training.evaluation import Evaluation, EvaluationSettings


def _config_check(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.override)
    sys.stdout.write(dump_config(config))
    return 0


def _prepare(args: argparse.Namespace) -> int:
    # Imported here so that commands that do not prepare data do not load OpenCV.
    from pero_training.data.directory import DirectoryDatasetWriter
    from pero_training.data.lmdb import ShardedLmdbWriter
    from pero_training.data.writing import DatasetError, DatasetWriter
    from pero_training.prepare.pipeline import (
        Grouping,
        PreparationError,
        SplitSpec,
        prepare_line_lists,
        prepare_page_xml,
        total_stats,
    )

    config = load_config(args.config, args.override)
    try:
        grouping = Grouping(
            source=args.source,
            document_pattern=args.document_pattern,
            split=SplitSpec.parse(args.split) if args.split else None,
        )
        settings = {
            "command": args.prepare_command,
            "inputs": [str(Path(p)) for p in args.inputs],
            "images": args.images,
            "images_lmdb": getattr(args, "images_lmdb", None),
            "source": args.source,
            "document_pattern": args.document_pattern,
            "split": args.split,
            "keep_empty": args.keep_empty,
            "jpeg_quality": args.jpeg_quality,
            "crop": config.crop.model_dump(mode="json") if args.prepare_command == "page-xml" else None,
        }
        writer: DatasetWriter
        if args.format == "lmdb":
            writer = ShardedLmdbWriter(
                args.output, args.image_format, args.resume, settings, shard_bytes=args.shard_mb << 20
            )
        else:
            writer = DirectoryDatasetWriter(args.output, args.image_format, args.resume, settings)
        if args.prepare_command == "page-xml":
            run = prepare_page_xml(
                args.inputs,
                writer,
                config.crop,
                grouping,
                args.images,
                args.workers,
                args.keep_empty,
                args.jpeg_quality,
            )
        else:
            run = prepare_line_lists(
                args.inputs,
                args.images,
                writer,
                grouping,
                args.workers,
                args.keep_empty,
                images_lmdb=args.images_lmdb,
                jpeg_quality=args.jpeg_quality,
            )
        totals = total_stats(writer.unit_stats())
        writer.close(
            {
                "command": args.prepare_command,
                "inputs": [str(Path(p)) for p in args.inputs],
                "grouping": {
                    "source": args.source,
                    "document_pattern": args.document_pattern,
                    "split": args.split,
                },
                "config": config.model_dump(mode="json"),
                "totals": totals,
                "last_run_messages": run["messages"],
            }
        )
    except (PreparationError, FileExistsError, DatasetError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(totals, ensure_ascii=False, indent=2) + "\n")
    return 0


def _data_convert(args: argparse.Namespace) -> int:
    from pero_training.data.directory import read_directory_units
    from pero_training.data.lmdb import ShardedLmdbWriter, write_units
    from pero_training.data.writing import DatasetError
    from pero_training.prepare.pipeline import total_stats

    source = Path(args.source)
    try:
        meta = json.loads((source / "dataset.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.stderr.write(f"error: {source} is not a finished directory dataset (no dataset.json)\n")
        return 2
    settings = {"converted_from": str(source), "source_settings": meta.get("settings")}
    try:
        writer = ShardedLmdbWriter(
            args.output,
            meta["settings"]["image_format"],
            args.resume,
            settings,
            shard_bytes=args.shard_mb << 20,
        )
        write_units(read_directory_units(source), writer)
        totals = total_stats(writer.unit_stats())
        info = {k: v for k, v in meta.items() if k not in ("format", "format_version", "settings")}
        writer.close({**info, "converted_from": str(source), "totals": totals})
    except (FileExistsError, DatasetError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(totals, ensure_ascii=False, indent=2) + "\n")
    return 0


def _data_stats(args: argparse.Namespace) -> int:
    from pero_training.data.lmdb import LineDataset
    from pero_training.data.stats import dataset_stats, validate_dataset

    try:
        dataset = LineDataset(args.dataset, alignments=args.alignments)
    except (FileNotFoundError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    result: dict[str, object] = dataset_stats(dataset, args.line_height)
    if dataset.alignments is not None:
        meta = dataset.alignments.meta
        alignment_set: dict[str, object] = {"path": str(dataset.alignments.path)}
        alignment_set.update({key: meta[key] for key in ("entries", "summary") if key in meta})
        result["alignment_set"] = alignment_set
    problems = 0
    if args.validate:
        logger = logging.getLogger("pero_training.data")
        validation = validate_dataset(dataset, progress=lambda n: logger.info("%d records checked", n))
        result["validation"] = validation
        problems = validation["problems"]
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 1 if problems else 0


def _data_align(args: argparse.Namespace) -> int:
    import torch

    from pero_training.alignment.ctc import AlignmentSettings
    from pero_training.alignment.frames import load_frames
    from pero_training.alignment.run import align_dataset
    from pero_training.alignment.screen import ScreenSettings
    from pero_training.data.lmdb import LineDataset
    from pero_training.data.writing import DatasetError
    from pero_training.models.checkpoint import CheckpointError

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger = logging.getLogger("pero_training.alignment")
    try:
        dataset = LineDataset(args.dataset)
        samples = _selected_samples(dataset, args.split)
        settings = AlignmentSettings(
            max_cer=args.max_cer,
            max_unsupported=args.max_unsupported,
            min_confidence=args.min_confidence,
            edge_margin=args.edge_margin,
        )
        screen = ScreenSettings(
            threshold=args.screen_threshold,
            window=args.screen_window,
            min_bad=args.screen_min_bad,
            min_kept=args.screen_min_kept,
        )
        frames = load_frames(args.model, device)
        summary = align_dataset(
            dataset,
            frames,
            args.output,
            samples,
            settings,
            screen,
            max_pixels=args.max_pixels,
            max_samples=args.max_samples,
            chunk_lines=args.chunk_lines,
            workers=args.workers,
            resume=args.resume,
            selection={"splits": sorted(args.split)},
            progress=lambda done, total: logger.info("%d / %d lines aligned", done, total),
        )
    except (FileNotFoundError, FileExistsError, ValueError, DatasetError, CheckpointError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


def _data_screen_export(args: argparse.Namespace) -> int:
    from pero_training.alignment.export import export_screened
    from pero_training.data.alignments import AlignmentSet
    from pero_training.data.lmdb import LineDataset
    from pero_training.data.writing import DatasetError

    logger = logging.getLogger("pero_training.alignment")
    try:
        summary = export_screened(
            LineDataset(args.dataset),
            AlignmentSet(args.alignments),
            args.output,
            chunk_lines=args.chunk_lines,
            jpeg_quality=args.jpeg_quality,
            resume=args.resume,
            progress=lambda done, total: logger.info("%d / %d lines exported", done, total),
            splits=tuple(args.split or ["train"]),
        )
    except (FileNotFoundError, FileExistsError, ValueError, DatasetError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


def _data_align_preview(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    from pero_training.alignment.preview import render_preview
    from pero_training.contracts import AlignmentStatus
    from pero_training.data.lmdb import LineDataset

    try:
        dataset = LineDataset(args.dataset, alignments=args.alignments)
        samples = _selected_samples(dataset, args.split)
    except (FileNotFoundError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    assert dataset.alignments is not None
    if args.status:
        entries = {
            sample: entry
            for sample, entry in dataset.alignments.entries()
            if entry["alignment"]["status"] in args.status
        }
        samples = samples[np.isin(samples, np.fromiter(entries, dtype=np.int64, count=len(entries)))]
    if len(samples) == 0:
        sys.stderr.write("error: no lines selected\n")
        return 2
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(samples, size=min(args.lines, len(samples)), replace=False))
    lines = []
    for sample in chosen.tolist():
        entry = dataset.alignments.entry(sample)
        lines.append((dataset[sample], None if entry is None else entry["report"]))
    collage = render_preview(lines, args.line_height, args.font, args.scale)
    if not cv2.imwrite(args.output, collage):
        sys.stderr.write(f"error: cannot write {args.output}\n")
        return 2
    statuses = [str(AlignmentStatus(s)) for s in args.status]
    sys.stdout.write(json.dumps({"output": args.output, "lines": len(chosen), "status": statuses}) + "\n")
    return 0


def _data_window_preview(args: argparse.Namespace) -> int:
    from collections import Counter

    import cv2

    from pero_training.augment import RecordAugmenter
    from pero_training.data.lmdb import LineDataset
    from pero_training.data.window_preview import render_windows
    from pero_training.data.windows import PageWindows, WindowSettings

    config = load_config(args.config, args.override)
    augmentation = config.augmentation
    active = augmentation.geometry.probability > 0 or augmentation.pixel.jpeg.probability > 0
    try:
        if args.windows < 1 or args.scale <= 0:
            raise ValueError("--windows and --scale must be positive")
        settings = WindowSettings(
            width=args.width,
            gap=args.gap,
            line_height=config.preprocessing.line_height,
            min_lines=args.min_lines,
            edge_margin=args.edge_margin,
            min_confidence=args.min_confidence,
        )
        dataset = LineDataset(args.dataset, alignments=args.alignments)
        samples = _selected_samples(dataset, args.split)
        augment = RecordAugmenter(augmentation) if active else None
        pages = PageWindows(dataset, settings, samples, args.seed, augment)
        draws = [pages.draw(number) for number in range(args.windows)]
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    windows = [draw.window for draw in draws]
    if not cv2.imwrite(args.output, render_windows(windows, settings, args.font, args.scale)):
        sys.stderr.write(f"error: cannot write {args.output}\n")
        return 2
    pieces = [piece for window in windows for piece in window.placement.slices]
    summary = {
        "output": args.output,
        "windows": len(windows),
        "rejected": dict(Counter(reason for draw in draws for reason in draw.rejected)),
        "lines_per_window": round(len(pieces) / len(windows), 2),
        "cut_lines": sum(not (piece.starts_line and piece.ends_line) for piece in pieces),
        "filled": round(sum(w.placement.context_width for w in windows) / len(windows) / settings.width, 3),
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


def _data_benchmark(args: argparse.Namespace) -> int:
    from pero_training.data.batching import BatchLimits
    from pero_training.data.stats import benchmark_loading

    limits = BatchLimits(
        line_height=args.line_height,
        max_samples=args.max_samples,
        max_pixels=args.max_pixels,
        max_target_length=args.max_target_length,
        target_overhead=args.target_overhead,
    )
    result = benchmark_loading(
        args.dataset, limits, args.batches, args.workers, args.split or None, cold=args.cold
    )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


def _data_augment_preview(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np
    import torch

    from pero_training.augment.preview import render_preview
    from pero_training.data.lmdb import LineDataset

    config = load_config(args.config, args.override)
    try:
        dataset = LineDataset(args.dataset)
    except (FileNotFoundError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    try:
        samples = _selected_samples(dataset, args.split)
    except ValueError as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(samples, size=min(args.lines, len(samples)), replace=False))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    collage = render_preview(
        [dataset[int(i)] for i in chosen], config, args.variants, args.seed, device, args.font
    )
    if not cv2.imwrite(args.output, collage):
        sys.stderr.write(f"error: cannot write {args.output}\n")
        return 2
    sys.stdout.write(
        json.dumps({"output": args.output, "lines": len(chosen), "shape": list(collage.shape)}) + "\n"
    )
    return 0


def _selected_samples(dataset: LineDataset, splits: list[str]) -> np.ndarray:
    """All samples of ``dataset``, or those of the named ``splits``. Unknown split names and an empty
    selection are errors (ValueError)."""
    import numpy as np

    samples = np.arange(len(dataset))
    if splits:
        unknown = sorted(set(splits) - {name for name in dataset.splits if name is not None})
        if unknown:
            known = sorted(name for name in dataset.splits if name is not None)
            raise ValueError(f"unknown split(s) {unknown}; the dataset has {known}")
        wanted = [i for i, name in enumerate(dataset.splits) if name in splits]
        samples = samples[np.isin(dataset.index["split"], wanted)]
    if len(samples) == 0:
        raise ValueError("no lines selected")
    return samples


def _evaluate_predictions(args: argparse.Namespace) -> int:

    from pero_training.augment.preview import load_font
    from pero_training.data.lmdb import LineDataset
    from pero_training.evaluation import EvaluationSettings, evaluate_predictions
    from pero_training.evaluation.report import read_predictions
    from pero_training.text.normalization import NormalizationPolicy

    config = load_config(args.config, args.override)
    try:
        if args.font and config.evaluation.examples:
            load_font(12, args.font)  # fail before the evaluation, not after it
        dataset = LineDataset(args.dataset)
        predictions = read_predictions(args.predictions)
        samples = _selected_samples(dataset, args.split)
    except (OSError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    variants = ("diplomatic", "relaxed") if config.evaluation.relaxed else ("diplomatic",)
    settings = EvaluationSettings(NormalizationPolicy(config.text.normalization), variants)
    evaluation = evaluate_predictions(dataset, predictions, samples, settings)
    _write_evaluation(
        args, config, dataset, evaluation, settings, ("missing_predictions", "unused_predictions")
    )
    return 0


def _write_evaluation(
    args: argparse.Namespace,
    config: Config,
    dataset: LineDataset,
    evaluation: Evaluation,
    settings: EvaluationSettings,
    reported: tuple[str, ...] = (),
    extra: dict[str, object] | None = None,
) -> None:
    """Write the result files of an evaluation and print a one-line summary."""
    import cv2

    from pero_training.evaluation import summarize
    from pero_training.evaluation.report import render_examples, worst_lines, write_results

    summary = summarize(evaluation, settings)
    summary.update(
        {"dataset": str(Path(args.dataset).resolve()), "splits": args.split or None, **(extra or {})}
    )
    write_results(args.output, summary, evaluation, settings)
    if config.evaluation.examples:
        lines = worst_lines(evaluation, config.evaluation.examples)
        collage = render_examples(dataset, lines, settings, config.preprocessing.line_height, args.font)
        cv2.imwrite(str(Path(args.output) / "examples.png"), collage)
    overall = summary["metrics"]["diplomatic"]["overall"]
    brief = {k: summary[k] for k in ("evaluated", *reported, "fingerprint")}
    sys.stdout.write(json.dumps({**brief, **{k: overall[k] for k in ("cer", "wer", "line_accuracy")}}) + "\n")


def _sets_section(args: argparse.Namespace, section: str) -> bool:
    """Whether ``-c``/``-o`` set anything in a config ``section``."""
    import yaml

    if any(o.split("=", 1)[0].strip().split(".", 1)[0] == section for o in args.override):
        return True
    if args.config:
        data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        return isinstance(data, dict) and section in data
    return False


def _evaluate_model(args: argparse.Namespace) -> int:
    import torch

    from pero_training.augment.preview import load_font
    from pero_training.config import DecoderConfig, TextConfig
    from pero_training.data.batching import BatchLimits
    from pero_training.data.lmdb import LineDataset
    from pero_training.evaluation import EvaluationSettings, Recognizer, evaluate_recognizer
    from pero_training.models import DecoderOnlyRecognizer, EncoderDecoderRecognizer, build_recognizer
    from pero_training.models.bundle import load_model
    from pero_training.models.checkpoint import CheckpointError
    from pero_training.models.pero import (
        TRANSFORMER_MAX_STEPS,
        ExportError,
        PeroEngineRecognizer,
        PeroTransformerEngineRecognizer,
        engine_batch_size,
        engine_metadata,
        load_engine,
        max_input_width,
        network_from_model,
    )
    from pero_training.text.normalization import NormalizationPolicy

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    engine_file = args.checkpoint.endswith(".json")
    preset = args.preset or ("pero-0.8.0" if engine_file else "native")
    recognizer: Recognizer
    pero: PeroEngineRecognizer | PeroTransformerEngineRecognizer | None = None
    native_decoder: EncoderDecoderRecognizer | DecoderOnlyRecognizer | None = None
    try:
        if engine_file and preset in ("native", "windowed"):
            raise ValueError("an exported PERO engine runs only with a pero-* preset")
        if preset not in ("native", "windowed") and args.precision != "fp32":
            raise ValueError(
                f"preset {preset} runs in fp32 like the engine; --precision {args.precision} is for the "
                "native and windowed presets"
            )
        window_options = [
            f"--{name.replace('_', '-')}"
            for name in (
                "window_width",
                "window_gap",
                "window_overlap",
                "window_max_lines",
                "window_batch_size",
                "on_mismatch",
            )
            if getattr(args, name) is not None
        ]
        if window_options and preset != "windowed":
            raise ValueError(f"{', '.join(window_options)} apply only to the windowed preset")
        if (args.max_pixels is not None or args.max_lines is not None) and preset == "windowed":
            raise ValueError(
                "--max-pixels and --max-lines do not apply to the windowed preset (use --window-batch-size)"
            )
        if args.pero_batch_size is not None and preset != "pero-0.8.0":
            raise ValueError("--pero-batch-size applies only to the pero-0.8.0 preset")
        # Transformer engines: the engine's 210 tokens per line, or (pero-unbounded) the model's limit.
        max_steps = TRANSFORMER_MAX_STEPS if preset == "pero-0.8.0" else DecoderConfig().max_length
        requested = load_config(args.config, args.override)
        if engine_file:  # an exported PERO OCR engine, run like the engine
            if requested.preprocessing.channel_order != "bgr":
                raise ValueError("PERO OCR engines read BGR; preprocessing.channel_order must be bgr")
            pero = load_engine(args.checkpoint, device, None, max_steps)
            metadata = engine_metadata(args.checkpoint)
            if isinstance(pero, PeroTransformerEngineRecognizer):
                if pero.max_line_width is not None and preset == "pero-0.8.0":
                    raise ValueError(
                        f"the engine splits lines wider than max_line_width = {pero.max_line_width} px into "
                        "overlapping parts and merges their transcriptions; this is not emulated (windowed "
                        "inference is #10). Use --preset pero-unbounded to read whole lines, or run PERO OCR "
                        "and score its transcripts with `evaluate predictions`"
                    )
                if preset == "pero-unbounded" and "decoder_max_length" in metadata:
                    pero.max_steps = int(metadata["decoder_max_length"])  # the exported model's limit
            stored = metadata.get("text")
            text, normalization_source = (
                requested.text,
                "evaluation config (engine without pero_training metadata)",
            )
            if stored is not None:
                text, normalization_source = TextConfig.model_validate(stored), "model"
                if _sets_section(args, "text") and requested.text != text:
                    raise ValueError(
                        f"the engine's model normalizes text as {text.normalization}; "
                        "text.* cannot be overridden for it"
                    )
            config = requested.model_copy(
                update={
                    "preprocessing": requested.preprocessing.model_copy(update={"line_height": pero.height}),
                    "text": text,
                }
            )
            recognizer = pero
        else:
            loaded = load_model(args.checkpoint, device)
            # Model, preprocessing and text handling come from the model; evaluation options from -c/-o.
            config = loaded.config.model_copy(update={"evaluation": requested.evaluation})
            normalization_source = "model"
            height = config.preprocessing.line_height
            if preset in ("native", "windowed"):
                dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
                recognizer = build_recognizer(loaded.model, loaded.tokenizer, dtype)
                if isinstance(recognizer, EncoderDecoderRecognizer | DecoderOnlyRecognizer):
                    native_decoder = recognizer
            else:
                network = network_from_model(config, loaded.model.eval())
                symbols = loaded.tokenizer.vocabulary.symbols
                if config.model.decoder is not None:
                    if preset == "pero-unbounded":
                        max_steps = config.model.decoder.max_length
                    pero = PeroTransformerEngineRecognizer(network, symbols, height, device, None, max_steps)
                else:
                    pero = PeroEngineRecognizer(network, symbols, height, device)
                recognizer = pero
        max_width = None
        if pero is not None and preset == "pero-0.8.0":  # the engine's cap for its batch size
            pero.max_width = max_width = max_input_width(args.pero_batch_size or engine_batch_size(pero))
        if args.font and config.evaluation.examples:
            load_font(12, args.font)
        dataset = LineDataset(args.dataset)
        samples = _selected_samples(dataset, args.split)
    except (OSError, ValueError, CheckpointError, ExportError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    variants = ("diplomatic", "relaxed") if config.evaluation.relaxed else ("diplomatic",)
    settings = EvaluationSettings(NormalizationPolicy(config.text.normalization), variants)
    limits = BatchLimits(
        line_height=config.preprocessing.line_height,
        max_samples=args.max_lines or 32,
        max_pixels=args.max_pixels or 2_000_000,
    )
    precision = args.precision if preset in ("native", "windowed") else "fp32"
    windowed: dict[str, object] | None = None
    if preset == "windowed":
        from pero_training.inference.windowed import WindowedReader, WindowedSettings, evaluate_windowed

        try:
            if "\n" not in loaded.tokenizer.vocabulary:
                raise ValueError(
                    "the windowed preset needs a window-trained model (its vocabulary lacks the line "
                    "separator; docs/windows.md#training)"
                )
            window_settings = WindowedSettings(
                width=args.window_width or config.data.windows.width,
                gap=config.data.windows.gap if args.window_gap is None else args.window_gap,
                line_height=config.preprocessing.line_height,
                overlap=384 if args.window_overlap is None else args.window_overlap,
                max_lines=args.window_max_lines,
                on_mismatch=args.on_mismatch or "reread",
                batch_size=args.window_batch_size or 64,
            )
        except ValueError as error:
            sys.stderr.write(f"error: {error}\n")
            return 2
        reader = WindowedReader(recognizer, window_settings, device, config.preprocessing.channel_order)
        evaluation = evaluate_windowed(dataset, reader, samples, settings, workers=args.workers)
        evaluation.timing["conditions"] = {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "precision": precision,
        }
        windowed = {**window_settings.describe(), **evaluation.info["windowed"]}
    else:
        evaluation = evaluate_recognizer(
            dataset,
            recognizer,
            samples,
            limits,
            device,
            config.preprocessing.channel_order,
            settings,
            workers=args.workers,
            conditions={"checkpoint": str(Path(args.checkpoint).resolve()), "precision": precision},
        )
    if not evaluation.lines:
        sys.stderr.write(
            f"error: no line was evaluated: all {len(samples)} selected lines exceed the batch limits "
            "(raise --max-pixels)\n"
        )
        return 2
    layout = "PERO engine layout: 32 px zero padding on both sides, width rounded up to a multiple of 32"
    if preset == "native":
        layout = "whole lines, batch padding masked"
    elif preset == "windowed":
        layout = "lines of a page packed into windows, long lines in overlapping chunks (docs/windows.md)"
    elif isinstance(pero, PeroTransformerEngineRecognizer):
        layout += ", centred in 1088 px; greedy decoding from the boundary token"
    else:
        layout += ", all frames decoded"
    inference: dict[str, object] = {
        "preset": preset,
        "precision": precision,
        "channel_order": config.preprocessing.channel_order,
        "normalization_source": normalization_source,
        "input": layout,
        "max_input_width": max_width,
        "truncated_lines": pero.truncated if pero is not None else 0,
    }
    if windowed is not None:
        inference["windows"] = windowed
    decoder = pero if isinstance(pero, PeroTransformerEngineRecognizer) else native_decoder
    if decoder is not None:  # autoregressive: the token limit and the lines it cut
        limit = (
            decoder.max_steps if isinstance(decoder, PeroTransformerEngineRecognizer) else decoder.max_length
        )
        inference.update({"max_output_tokens": limit, "unterminated_lines": decoder.unterminated})
    if isinstance(pero, PeroTransformerEngineRecognizer) and pero.max_line_width is not None:
        # pero-unbounded only (pero-0.8.0 refuses it): lines were read whole, not split by the engine's rule.
        inference["ignored_max_line_width"] = pero.max_line_width
    _write_evaluation(
        args, config, dataset, evaluation, settings, ("excluded", "inference"), {"inference": inference}
    )
    return 0


def _evaluate_windows(args: argparse.Namespace) -> int:
    import torch

    from pero_training.data.index import IndexFlags
    from pero_training.data.lmdb import LineDataset
    from pero_training.data.windows import PageWindows, WindowCollator, WindowSettings
    from pero_training.evaluation.windows import (
        draw_windows,
        evaluate_windows,
        summarize_windows,
        window_record,
    )
    from pero_training.models import build_recognizer
    from pero_training.models.bundle import load_model
    from pero_training.models.checkpoint import CheckpointError
    from pero_training.text.normalization import NormalizationPolicy

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        if args.windows < 1 or args.batch_size < 1:
            raise ValueError("--windows and --batch-size must be positive")
        loaded = load_model(args.checkpoint, device)
        config = loaded.config
        stored = config.data.windows
        settings = WindowSettings(
            width=args.width or stored.width,
            gap=stored.gap if args.gap is None else args.gap,
            line_height=config.preprocessing.line_height,
            min_lines=args.min_lines or stored.min_lines,
            edge_margin=stored.edge_margin,
            min_confidence=stored.min_confidence,
        )
        dataset = LineDataset(args.dataset, args.alignments)
        samples = _selected_samples(dataset, args.split)
        samples = samples[dataset.index.has_flags(IndexFlags.ALIGNED_SPANS)[samples]]
        windows = PageWindows(dataset, settings, samples, seed=args.seed)
        drawn = draw_windows(windows, args.windows)
    except (OSError, ValueError, RuntimeError, CheckpointError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    recognizer = build_recognizer(loaded.model, loaded.tokenizer, dtype)
    collator = WindowCollator(settings, config.preprocessing.channel_order)
    policy = NormalizationPolicy(config.text.normalization)
    results, timing = evaluate_windows(recognizer, drawn, collator, args.batch_size, device, policy)
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "splits": args.split,
        "seed": args.seed,
        "settings": {
            k: getattr(settings, k) for k in ("width", "gap", "line_height", "min_lines", "edge_margin")
        },
        "alignments": None if dataset.alignments is None else str(dataset.alignments.path.resolve()),
        "alignments_fingerprint": None if dataset.alignments is None else dataset.alignments.fingerprint(),
        "min_confidence": settings.min_confidence,
        "separator_in_vocabulary": settings.separator in loaded.tokenizer.vocabulary,
        "precision": args.precision,
        "metrics": summarize_windows(results),
        # Windows cut by the decoder's token limit (model.decoder.max_length); None for CTC models.
        "max_output_tokens": None if config.model.decoder is None else config.model.decoder.max_length,
        "unterminated_windows": getattr(recognizer, "unterminated", None),
        "timing": timing,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output / "windows.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(window_record(result), ensure_ascii=False) + "\n")
    print(json.dumps(summary["metrics"], indent=2))
    return 0


def _evaluate_compare(args: argparse.Namespace) -> int:
    from pero_training.evaluation.report import compare

    try:
        first, second = (
            json.loads((Path(p) / "metrics.json").read_text(encoding="utf-8")) for p in args.runs
        )
        result = compare(first, second, args.variant)
    except (OSError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0 if result["comparable"] else 1


def _model_import_legacy(args: argparse.Namespace) -> int:
    import torch

    from pero_training.models import build_ctc_model, save_checkpoint
    from pero_training.models.legacy import LEGACY_NET, import_legacy_state_dict
    from pero_training.text.tokenizer import LayoutKind, tokenizer_from_config
    from pero_training.text.vocabulary import Vocabulary, VocabularyError

    try:
        engine = json.loads(Path(args.engine).read_text(encoding="utf-8"))
        if engine.get("net_name") != LEGACY_NET:
            raise ValueError(f"net {engine.get('net_name')!r} is not supported (only {LEGACY_NET})")
        overrides = [
            f"preprocessing.line_height={engine['line_px_height']}",
            f"crop.height={engine['line_px_height']}",
            f"crop.vertical_scale={engine['line_vertical_scale']}",
            *args.override,
        ]
        config = load_config(args.config, overrides)
        tokenizer = tokenizer_from_config(
            Vocabulary.from_pero_engine(args.engine), LayoutKind.CTC, config.text
        )
        model = build_ctc_model(config.model, tokenizer)
        import_legacy_state_dict(model, torch.load(args.weights, map_location="cpu", weights_only=True))
    except (OSError, KeyError, ValueError, VocabularyError, RuntimeError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    save_checkpoint(args.output, config, tokenizer, model, {"imported_from": LEGACY_NET})
    sys.stdout.write(json.dumps({"output": args.output, "classes": model.classes}) + "\n")
    return 0


def _train(args: argparse.Namespace) -> int:
    from pero_training.models.checkpoint import CheckpointError
    from pero_training.text.tokenizer import TokenizationError
    from pero_training.text.vocabulary import VocabularyError
    from pero_training.training import Trainer, TrainingError, finish_distributed, make_fabric

    if args.resume:
        if args.config or args.output or args.init or args.init_encoder:
            sys.stderr.write("error: --resume takes the config and output from the run directory\n")
            return 2
        output = Path(args.resume)
        config = load_config(output / "config.yaml", args.override, resolved=True)
    else:
        if not args.config:
            sys.stderr.write("error: give a config (-c) or --resume RUN_DIR\n")
            return 2
        config = load_config(args.config, args.override)
        output = Path(args.output) if args.output else config.run.output_dir  # type: ignore[assignment]
        if output is None:
            sys.stderr.write("error: give --output or run.output_dir\n")
            return 2
    fabric = make_fabric(config)
    fabric.launch()
    try:
        trainer = Trainer(
            config, output, fabric, init=args.init, resume=bool(args.resume), init_encoder=args.init_encoder
        )
        result = trainer.fit(until=args.until)
    except (OSError, ValueError, TrainingError, CheckpointError, VocabularyError, TokenizationError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    finish_distributed()
    if fabric.is_global_zero:
        sys.stdout.write(json.dumps(result) + "\n")
    return 0


def _data_vocabulary(args: argparse.Namespace) -> int:
    from collections import Counter

    from pero_training.data.lmdb import LineDataset
    from pero_training.text.normalization import NormalizationPolicy, normalize
    from pero_training.text.vocabulary import Vocabulary, describe_symbol

    config = load_config(args.config, args.override)
    policy = NormalizationPolicy(config.text.normalization)
    counts: Counter[str] = Counter()  # one pass over the metadata; no texts are kept, no images decoded
    lines = 0
    try:
        for path in args.datasets:
            dataset = LineDataset(path)
            for sample in _selected_samples(dataset, args.split).tolist():
                counts.update(normalize(dataset.metadata(sample)["text"], policy))
                lines += 1
    except (OSError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    vocabulary = Vocabulary.from_counts(counts, min_count=args.min_count)
    Path(args.output).write_text(
        json.dumps(vocabulary.to_json(), ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )
    dropped = [describe_symbol(s) for s in sorted(counts) if s not in vocabulary]
    sys.stdout.write(
        json.dumps(
            {"output": args.output, "symbols": len(vocabulary), "lines": lines, "dropped": dropped},
            ensure_ascii=False,
        )
        + "\n"
    )
    return 0


def _data_fingerprint(args: argparse.Namespace) -> int:
    from pero_training.data.lmdb import add_content_fingerprint
    from pero_training.data.writing import DatasetError

    results = {}
    try:
        for path in args.datasets:
            results[path] = add_content_fingerprint(path)
    except (OSError, ValueError, DatasetError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(results) + "\n")
    return 0


def _add_train_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    train = commands.add_parser(
        "train",
        help="train a model (see docs/training.md)",
        description="Train from scratch (-c CONFIG), warm-start from a checkpoint (--init) or resume a run "
        "(--resume RUN_DIR). Multi-GPU runs (training.devices > 1) launch their own processes.",
    )
    train.add_argument("-c", "--config", help="YAML config file")
    train.add_argument(
        "-o", "--override", action="append", default=[], metavar="KEY=VALUE", help="override a config value"
    )
    train.add_argument("--output", help="run directory (default: run.output_dir)")
    train.add_argument(
        "--init", metavar="CHECKPOINT", help="start from the weights and tokenizer of a checkpoint"
    )
    train.add_argument(
        "--init-encoder",
        metavar="CHECKPOINT",
        help="new encoder-decoder with the backbone and encoder of a trained CTC checkpoint",
    )
    train.add_argument("--resume", metavar="RUN_DIR", help="continue a run from its latest checkpoint")
    train.add_argument(
        "--until",
        type=int,
        metavar="STEP",
        help="stop after this step and write latest.pt (e.g. time-limited jobs); --resume continues",
    )
    train.set_defaults(handler=_train)


def _model_adapter(args: argparse.Namespace) -> int:
    import torch

    from pero_training.models import load_checkpoint
    from pero_training.models.checkpoint import CheckpointError
    from pero_training.models.lora import ADAPTER_FORMAT, ADAPTER_FORMAT_VERSION

    try:
        loaded = load_checkpoint(args.checkpoint)
        lora = (loaded.training or {}).get("lora")
        if lora is None:
            raise ValueError(f"{args.checkpoint} is not a training checkpoint of a LoRA run")
        if not lora["adapter_only"]:
            raise ValueError(
                "the run also trained parameters other than the adapters (training.finetune.lora.trainable "
                "or unfrozen parts); its adapters alone do not reproduce it: use the checkpoint itself"
            )
        settings = loaded.config.training.finetune.lora
        assert settings is not None
        adapters = {k: v for k, v in lora["state"].items() if not k.endswith(".weight")}
        data = {
            "format": ADAPTER_FORMAT,
            "format_version": ADAPTER_FORMAT_VERSION,
            "lora": settings.model_dump(mode="json"),
            "base_fingerprint": lora["base_fingerprint"],
            "adapters": adapters,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, args.output)
    except (OSError, ValueError, CheckpointError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    count = sum(v.numel() for v in adapters.values())
    print(json.dumps({"output": args.output, "adapters": len(adapters) // 2, "parameters": count}))
    return 0


def _model_apply_adapter(args: argparse.Namespace) -> int:
    import torch

    from pero_training.models import load_checkpoint, save_checkpoint
    from pero_training.models.checkpoint import CheckpointError
    from pero_training.models.lora import (
        ADAPTER_FORMAT,
        LoraError,
        apply_lora,
        load_lora_state,
        merged_state_dict,
        state_fingerprint,
    )

    try:
        base = load_checkpoint(args.base)
        adapter = torch.load(args.adapter, map_location="cpu", weights_only=True)
        if not isinstance(adapter, dict) or adapter.get("format") != ADAPTER_FORMAT:
            raise ValueError(f"{args.adapter} is not a LoRA adapter file")
        fingerprint = state_fingerprint(base.model.state_dict())
        if fingerprint != adapter["base_fingerprint"]:
            raise ValueError(
                f"the adapter belongs to another base model (fingerprint {adapter['base_fingerprint']}, this "
                f"one {fingerprint})"
            )
        lora = adapter["lora"]
        apply_lora(base.model, lora["targets"], lora["rank"], lora["alpha"], 0.0)
        load_lora_state(base.model, adapter["adapters"], adapters_only=True)
        save_checkpoint(
            args.output, base.config, base.tokenizer, base.model, state_dict=merged_state_dict(base.model)
        )
    except (OSError, ValueError, KeyError, RuntimeError, CheckpointError, LoraError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    print(json.dumps({"output": args.output, "base_fingerprint": fingerprint}))
    return 0


def _model_export(args: argparse.Namespace) -> int:
    from pero_training.models.bundle import load_model, save_bundle
    from pero_training.models.checkpoint import CheckpointError
    from pero_training.models.pero import ExportError, export_pero_engine

    try:
        loaded = load_model(args.checkpoint)
        state = (loaded.training or {}).get("state", {})
        info = {"source": str(Path(args.checkpoint).resolve()), "step": state.get("step")}
        result: dict[str, Any] = {"output": args.output, "format": args.format}
        if args.format == "bundle":
            save_bundle(args.output, loaded.config, loaded.tokenizer, loaded.model, info)
        elif args.format == "hf":
            try:
                from pero_training.hf import save_pretrained
            except ImportError as error:
                raise ExportError(f"--format hf needs the hf extra (uv sync --extra hf): {error}") from None
            output = Path(args.output)
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise ExportError(
                    f"{output} exists and is not an empty directory; export into a new directory"
                )
            save_pretrained(output, loaded.config, loaded.tokenizer, loaded.model)
        else:
            root = export_pero_engine(
                args.output, loaded.config, loaded.tokenizer, loaded.model, info, args.python
            )
            engine = json.loads((root / "ocr_engine.json").read_text(encoding="utf-8"))
            result["checkpoint_scripted_on"] = device = engine["pero_training"]["checkpoint_scripted_on"]
            result["page_parser"] = engine["pero_training"]["page_parser"]
            if device == "cpu" and loaded.config.model.encoder.type == "multiscale_rnn":
                sys.stderr.write(
                    "warning: no GPU in the exporting environment: model.pt is the CPU file; PERO OCR "
                    "runs it on GPUs too, but repacks the recurrent weights on every call (export on a GPU "
                    "machine for the faster file)\n"
                )
    except (OSError, CheckpointError, ExportError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(json.dumps(result) + "\n")
    return 0


def _add_model_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    model = commands.add_parser("model", help="model checkpoints")
    model_commands = model.add_subparsers(dest="model_command", required=True, metavar="COMMAND")
    legacy = model_commands.add_parser(
        "import-legacy", help="convert PERO VGG_LSTM_B64_L17_S4_CB4 training weights to a checkpoint"
    )
    legacy.add_argument("engine", help="the model's ocr_engine.json (characters, line height, net name)")
    legacy.add_argument("weights", help="legacy training state dict (checkpoint_*.pth)")
    legacy.add_argument("--output", required=True, help="checkpoint to write")
    legacy.add_argument("-c", "--config", help="YAML config")
    legacy.add_argument(
        "-o", "--override", action="append", default=[], metavar="KEY=VALUE", help="override a config value"
    )
    legacy.set_defaults(handler=_model_import_legacy)
    adapter = model_commands.add_parser(
        "adapter", help="write the LoRA adapters of a training checkpoint to an adapter-only file"
    )
    adapter.add_argument("checkpoint", help="training checkpoint of a LoRA run (checkpoints/latest.pt)")
    adapter.add_argument("--output", required=True, help="adapter file to write (.pt)")
    adapter.set_defaults(handler=_model_adapter)
    apply = model_commands.add_parser(
        "apply-adapter", help="merge a LoRA adapter file into its base checkpoint (an ordinary checkpoint)"
    )
    apply.add_argument("base", help="the checkpoint the adapters were trained on (checked by fingerprint)")
    apply.add_argument("adapter", help="adapter file (model adapter)")
    apply.add_argument("--output", required=True, help="merged checkpoint to write (.pt)")
    apply.set_defaults(handler=_model_apply_adapter)
    export = model_commands.add_parser(
        "export",
        help="export a checkpoint as an inference bundle, a PERO OCR engine or a Hugging Face model "
        "(docs/export.md)",
    )
    export.add_argument("checkpoint", help="model checkpoint (.pt) or inference bundle (directory)")
    export.add_argument("--output", required=True, help="output directory")
    export.add_argument(
        "--format",
        choices=["bundle", "pero-ocr", "hf"],
        default="bundle",
        help="bundle: native inference bundle; pero-ocr: ocr_engine.json + TorchScript (and the bundle); "
        "hf: Hugging Face Transformers directory (needs the hf extra)",
    )
    export.add_argument(
        "--python",
        help="pero-ocr: the Python of an environment with torch < 2.16 (e.g. the pero-ocr one) to write the "
        "TorchScript network; default: this process (needs torch < 2.16)",
    )
    export.set_defaults(handler=_model_export)


def _add_evaluate_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    evaluate = commands.add_parser("evaluate", help="evaluate OCR results and compare evaluations")
    evaluate_commands = evaluate.add_subparsers(dest="evaluate_command", required=True, metavar="COMMAND")
    predictions = evaluate_commands.add_parser(
        "predictions", help="score precomputed predictions (JSONL: line_id, text[, confidence])"
    )
    predictions.add_argument("dataset", help="LMDB dataset with the references")
    predictions.add_argument("predictions", help="JSONL file of predictions")
    predictions.add_argument("--output", required=True, help="directory for metrics.json, lines.jsonl, ...")
    predictions.add_argument("--split", action="append", default=[], help="evaluate only these splits")
    predictions.add_argument("-c", "--config", help="YAML config (text and evaluation sections)")
    predictions.add_argument(
        "-o", "--override", action="append", default=[], metavar="KEY=VALUE", help="override a config value"
    )
    predictions.add_argument("--font", help="TrueType font for examples.png")
    predictions.set_defaults(handler=_evaluate_predictions)
    model = evaluate_commands.add_parser("model", help="evaluate a model on a dataset")
    model.add_argument(
        "checkpoint",
        help="model checkpoint (.pt), inference bundle (directory) or exported PERO OCR engine "
        "(ocr_engine.json, run like the engine; uses -c/-o for text normalization)",
    )
    model.add_argument("dataset", help="LMDB dataset with the references")
    model.add_argument("--output", required=True, help="directory for metrics.json, lines.jsonl, ...")
    model.add_argument("--split", action="append", default=[], help="evaluate only these splits")
    model.add_argument("--device", help="torch device (default: cuda if available)")
    model.add_argument(
        "--precision", choices=["fp32", "bf16", "fp16"], default="fp32", help="native and windowed presets"
    )
    model.add_argument(
        "--preset",
        choices=["native", "pero-0.8.0", "pero-unbounded", "windowed"],
        help="native: as in validation (default for checkpoints and bundles); pero-0.8.0: the PERO OCR 0.8.0 "
        "engine's input layout and width cap (default for ocr_engine.json); pero-unbounded: the same "
        "layout without the cap (docs/export.md); windowed: a window-trained model reads the lines of each "
        "page packed into windows (docs/windows.md#windowed-inference)",
    )
    model.add_argument("--window-width", type=int, help="windowed: window width (default: the model's)")
    model.add_argument(
        "--window-gap", type=int, help="windowed: columns between lines (default: the model's)"
    )
    model.add_argument(
        "--window-overlap", type=int, help="windowed: least overlap of the chunks of long lines (default 384)"
    )
    model.add_argument("--window-max-lines", type=int, help="windowed: most lines per window")
    model.add_argument("--window-batch-size", type=int, help="windowed: windows per batch (default 64)")
    model.add_argument(
        "--on-mismatch",
        choices=["reread", "keep"],
        help="windowed: a window whose prediction has another number of lines: read its lines again alone "
        "(reread, default), or assign the parts in order (keep)",
    )
    model.add_argument(
        "--pero-batch-size",
        type=int,
        help="pero-0.8.0: the engine batch size that sets its width cap, 480 px per line (default: the "
        "engine's, 8 for CTC and 16 for the Transformer engine)",
    )
    model.add_argument(
        "--max-pixels",
        type=int,
        help="input pixels per batch (default 2,000,000; not for the windowed preset)",
    )
    model.add_argument(
        "--max-lines", type=int, help="lines per batch (default 32; not for the windowed preset)"
    )
    model.add_argument("--workers", type=int, default=2, help="data loader workers")
    model.add_argument("-c", "--config", help="YAML config (evaluation section)")
    model.add_argument(
        "-o", "--override", action="append", default=[], metavar="KEY=VALUE", help="override a config value"
    )
    model.add_argument("--font", help="TrueType font for examples.png")
    model.set_defaults(handler=_evaluate_model)
    windows = evaluate_commands.add_parser(
        "windows", help="evaluate a model on multi-line windows of an aligned dataset (docs/windows.md)"
    )
    windows.add_argument("checkpoint", help="model checkpoint (.pt) or inference bundle (directory)")
    windows.add_argument("dataset", help="LMDB dataset with the references")
    windows.add_argument(
        "--alignments", help="alignment set of the dataset (default: alignments in the records)"
    )
    windows.add_argument("--output", required=True, help="directory for metrics.json and windows.jsonl")
    windows.add_argument("--split", action="append", default=[], help="draw windows only from these splits")
    windows.add_argument("--windows", type=int, default=1000, help="number of windows (default 1000)")
    windows.add_argument("--seed", type=int, default=0, help="seed of the window draws (default 0)")
    windows.add_argument("--width", type=int, help="window width (default: the model's data.windows.width)")
    windows.add_argument("--gap", type=int, help="columns between lines (default: the model's)")
    windows.add_argument("--min-lines", type=int, help="least lines per window (default: the model's)")
    windows.add_argument("--batch-size", type=int, default=16, help="windows per batch (default 16)")
    windows.add_argument("--device", help="torch device (default: cuda if available)")
    windows.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    windows.set_defaults(handler=_evaluate_windows)
    comparison = evaluate_commands.add_parser(
        "compare", help="compare two evaluation directories (exit code 1 if not on identical lines)"
    )
    comparison.add_argument("runs", nargs=2, help="two evaluation directories")
    comparison.add_argument("--variant", default="diplomatic", choices=["diplomatic", "relaxed"])
    comparison.set_defaults(handler=_evaluate_compare)


def _add_data_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    data = commands.add_parser("data", help="convert, inspect, align, validate and benchmark datasets")
    data_commands = data.add_subparsers(dest="data_command", required=True, metavar="COMMAND")
    convert = data_commands.add_parser("convert", help="convert a directory dataset to sharded LMDB")
    convert.add_argument("source", help="finished directory dataset")
    convert.add_argument("--output", required=True, help="output LMDB dataset directory")
    convert.add_argument("--shard-mb", type=int, default=4096, help="shard size in MiB (default 4096)")
    convert.add_argument("--resume", action="store_true", help="continue an interrupted conversion")
    convert.set_defaults(handler=_data_convert)
    vocabulary = data_commands.add_parser(
        "vocabulary", help="build a vocabulary (JSON list of symbols) from the texts of LMDB datasets"
    )
    vocabulary.add_argument("datasets", nargs="+", help="LMDB dataset directories")
    vocabulary.add_argument("--output", required=True, help="output JSON file")
    vocabulary.add_argument("--split", action="append", default=[], help="only these splits (repeatable)")
    vocabulary.add_argument("--min-count", type=int, default=1, help="drop symbols seen fewer times")
    vocabulary.add_argument("-c", "--config", help="config (its text.normalization is used)")
    vocabulary.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE")
    vocabulary.set_defaults(handler=_data_vocabulary)
    fingerprint = data_commands.add_parser(
        "fingerprint",
        help="add the content fingerprint to LMDB datasets finished without one (verify it otherwise)",
    )
    fingerprint.add_argument("datasets", nargs="+", help="LMDB dataset directories")
    fingerprint.set_defaults(handler=_data_fingerprint)
    stats = data_commands.add_parser("stats", help="statistics of an LMDB dataset (from its index)")
    stats.add_argument("dataset")
    stats.add_argument("--line-height", type=int, default=48, help="model input height for input widths")
    stats.add_argument("--alignments", help="read the dataset with this alignment set (data align)")
    stats.add_argument(
        "--validate", action="store_true", help="also read and check every record (exit code 1 on problems)"
    )
    stats.set_defaults(handler=_data_stats)
    align = data_commands.add_parser(
        "align",
        help="align transcriptions to line crops with a CTC model into an alignment set",
        description="Forced alignment of the ground-truth transcriptions of an LMDB dataset with a CTC "
        "model: an exported PERO OCR CTC engine (ocr_engine.json) or a CTC checkpoint/bundle of this "
        "package. The alignments go into a new alignment set directory (the dataset is not changed); "
        "read the dataset with it via LineDataset(path, alignments=...). See docs/alignment.md.",
    )
    align.add_argument("dataset", help="LMDB dataset directory")
    align.add_argument("--model", required=True, help="ocr_engine.json, CTC checkpoint or bundle")
    align.add_argument("--output", required=True, help="alignment set directory to write")
    align.add_argument("--split", action="append", default=[], help="only these splits (repeatable)")
    align.add_argument("--device", help="default: cuda if available")
    align.add_argument("--resume", action="store_true", help="continue an interrupted run")
    align.add_argument(
        "--max-cer",
        type=float,
        default=0.3,
        help="fail lines whose greedy transcription has a higher CER against the text (default 0.3)",
    )
    align.add_argument(
        "--max-unsupported",
        type=float,
        default=0.1,
        help="fail lines with more units containing symbols the model lacks (fraction, default 0.1)",
    )
    align.add_argument(
        "--min-confidence", type=float, default=0.0, help="drop spans with a lower confidence (default 0)"
    )
    align.add_argument(
        "--edge-margin",
        type=float,
        default=0.25,
        help="extend the first and last span by this many line heights (default 0.25)",
    )
    align.add_argument(
        "--screen-threshold",
        type=float,
        default=ScreenDefaults.threshold,
        help=f"screening: a character is bad above this regret, in nats (default {ScreenDefaults.threshold})",
    )
    align.add_argument(
        "--screen-window",
        type=int,
        default=ScreenDefaults.window,
        help=f"screening: characters per window (default {ScreenDefaults.window})",
    )
    align.add_argument(
        "--screen-min-bad",
        type=int,
        default=ScreenDefaults.min_bad,
        help=f"screening: bad characters in a window that make a bad run (default {ScreenDefaults.min_bad})",
    )
    align.add_argument(
        "--screen-min-kept",
        type=float,
        default=ScreenDefaults.min_kept,
        help=f"screening: drop instead of trim below this fraction of characters (default "
        f"{ScreenDefaults.min_kept})",
    )
    align.add_argument("--max-pixels", type=int, default=4_000_000, help="input pixels per batch")
    align.add_argument("--max-samples", type=int, default=128, help="lines per batch")
    align.add_argument("--chunk-lines", type=int, default=10_000, help="lines per committed chunk")
    align.add_argument("--workers", type=int, default=2, help="data loading workers (default 2)")
    align.set_defaults(handler=_data_align)
    screen_export = data_commands.add_parser(
        "screen-export",
        help="write a copy of a dataset without the lines its screening dropped, trimmed lines cut",
        description="Apply the screening verdicts of an alignment set (data align) to its dataset: drop "
        "lines, cut trimmed lines to their kept text and columns, copy the rest unchanged. Only the train "
        "split is screened unless --split says otherwise: screened test sets flatter the screening model. "
        "See docs/alignment.md#screening.",
    )
    screen_export.add_argument("dataset", help="LMDB dataset directory")
    screen_export.add_argument("--alignments", required=True, help="alignment set of the dataset")
    screen_export.add_argument("--output", required=True, help="LMDB dataset directory to write")
    screen_export.add_argument("--chunk-lines", type=int, default=10_000, help="lines per committed unit")
    screen_export.add_argument(
        "--jpeg-quality", type=int, default=95, help="JPEG quality of trimmed lines (default 95)"
    )
    screen_export.add_argument(
        "--split",
        action="append",
        default=[],
        help="screen the lines of this split (repeatable; default train); other splits are copied unchanged",
    )
    screen_export.add_argument("--resume", action="store_true", help="continue an interrupted export")
    screen_export.set_defaults(handler=_data_screen_export)
    align_preview = data_commands.add_parser(
        "align-preview", help="render lines with their alignment spans (PNG/JPEG collage)"
    )
    align_preview.add_argument("dataset", help="LMDB dataset directory")
    align_preview.add_argument("--alignments", required=True, help="alignment set directory")
    align_preview.add_argument("--output", required=True, help="image file to write, e.g. preview.png")
    align_preview.add_argument("--lines", type=int, default=12, help="number of random lines (default 12)")
    align_preview.add_argument(
        "--status",
        action="append",
        default=[],
        choices=["aligned", "partial", "failed"],
        help="only lines of the set with this status (repeatable)",
    )
    align_preview.add_argument("--split", action="append", default=[], help="only these splits")
    align_preview.add_argument("--seed", type=int, default=0)
    align_preview.add_argument("--line-height", type=int, default=48, help="row height (default 48)")
    align_preview.add_argument("--scale", type=float, default=1.5, help="enlargement (default 1.5)")
    align_preview.add_argument("--font", help="TrueType font for the texts (default: a Unicode font found)")
    align_preview.set_defaults(handler=_data_align_preview)
    window_preview = data_commands.add_parser(
        "window-preview", help="render random multi-line windows with their labels (PNG/JPEG collage)"
    )
    window_preview.add_argument("dataset", help="LMDB dataset directory")
    window_preview.add_argument(
        "--alignments", help="alignment set directory (default: the alignments stored in the dataset)"
    )
    window_preview.add_argument("--output", required=True, help="image file to write, e.g. windows.png")
    window_preview.add_argument("--windows", type=int, default=12, help="number of windows (default 12)")
    window_preview.add_argument("--split", action="append", default=[], help="only these splits")
    window_preview.add_argument("--seed", type=int, default=0)
    window_preview.add_argument("--width", type=int, default=3072, help="window width (default 3072)")
    window_preview.add_argument("--gap", type=int, default=32, help="columns between lines (default 32)")
    window_preview.add_argument("--min-lines", type=int, default=2, help="lines per window (default 2)")
    window_preview.add_argument(
        "--edge-margin", type=float, default=0.1, help="cut distance from characters, in line heights"
    )
    window_preview.add_argument(
        "--min-confidence", type=float, default=0.5, help="of the characters next to a cut (default 0.5)"
    )
    window_preview.add_argument("--scale", type=float, default=0.6, help="output scale (default 0.6)")
    window_preview.add_argument("--font", help="TrueType font for the texts (default: a Unicode font found)")
    window_preview.add_argument(
        "-c", "--config", help="YAML config (preprocessing.line_height and augmentation.geometry)"
    )
    window_preview.add_argument(
        "-o", "--override", action="append", default=[], metavar="KEY=VALUE", help="override a config value"
    )
    window_preview.set_defaults(handler=_data_window_preview)
    bench = data_commands.add_parser("benchmark", help="measure loading of training batches")
    bench.add_argument("dataset")
    bench.add_argument("--batches", type=int, default=200)
    bench.add_argument("--workers", type=int, default=0)
    bench.add_argument("--split", action="append", default=[], help="use only these splits (repeatable)")
    bench.add_argument("--line-height", type=int, default=48)
    bench.add_argument("--cold", action="store_true", help="evict the dataset from the page cache first")
    bench.add_argument("--max-samples", type=int, default=32, help="samples per batch")
    bench.add_argument("--max-pixels", type=int, help="padded pixels per batch")
    bench.add_argument(
        "--max-target-length", type=int, help="padded target tokens (NFC characters) per batch"
    )
    bench.add_argument("--target-overhead", type=int, default=0, help="special tokens per target (e.g. EOS)")
    bench.set_defaults(handler=_data_benchmark)
    preview = data_commands.add_parser(
        "augment-preview", help="render augmented lines next to their transcriptions (PNG/JPEG collage)"
    )
    preview.add_argument("dataset")
    preview.add_argument("--output", required=True, help="image file to write, e.g. preview.png")
    preview.add_argument("-c", "--config", help="YAML config (preprocessing and augmentation sections)")
    preview.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. -o augmentation.preset=handwriting (repeatable)",
    )
    preview.add_argument("--lines", type=int, default=12, help="number of random lines (default 12)")
    preview.add_argument("--variants", type=int, default=4, help="augmented rows per line (default 4)")
    preview.add_argument("--seed", type=int, default=0)
    preview.add_argument("--split", action="append", default=[], help="use only these splits (repeatable)")
    preview.add_argument("--device", help="device of pixel augmentation (default: cuda if available)")
    preview.add_argument("--font", help="TrueType font for transcriptions (default: a Unicode font found)")
    preview.set_defaults(handler=_data_augment_preview)


def _add_prepare_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-c", "--config", help="YAML config (the crop section applies to page-xml)")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. -o crop.height=64 (repeatable)",
    )
    parser.add_argument("--output", required=True, help="output dataset directory")
    parser.add_argument(
        "--format",
        choices=["lmdb", "directory"],
        default="lmdb",
        help="sharded LMDB (training format, default) or a directory of image files (inspection)",
    )
    parser.add_argument("--shard-mb", type=int, default=4096, help="LMDB shard size in MiB (default 4096)")
    parser.add_argument("--source", help="source/dataset name stored with every record")
    parser.add_argument(
        "--document-pattern",
        metavar="REGEX",
        help="regex on the page (or line) ID whose group 1 is the document ID; default: the page ID",
    )
    parser.add_argument("--split", metavar="SPEC", help="split documents, e.g. train=0.9,val=0.05,test=0.05")
    parser.add_argument("--image-format", choices=["jpg", "png"], default="jpg")
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        choices=range(1, 101),
        default=95,
        metavar="1-100",
        help="quality of encoded JPEG crops (default 95); imported JPEG lines are stored as they are",
    )
    parser.add_argument("--workers", type=int, default=0, help="parallel worker processes (0 = none)")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted preparation")
    parser.add_argument("--keep-empty", action="store_true", help="keep lines with empty transcriptions")


class ScreenDefaults:
    """Defaults of `pero_training.alignment.screen.ScreenSettings` (no torch import for --help; tested)."""

    threshold = 5.0
    window = 5
    min_bad = 3
    min_kept = 0.5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pero-training", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    config_parser = commands.add_parser("config", help="inspect configuration files")
    config_commands = config_parser.add_subparsers(dest="config_command", required=True, metavar="COMMAND")
    check = config_commands.add_parser(
        "check", help="validate a config file and print the resolved config (all defaults filled in)"
    )
    check.add_argument("config", nargs="?", help="YAML config file; omit to print the defaults")
    check.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a value, e.g. -o preprocessing.line_height=64 (repeatable)",
    )
    check.set_defaults(handler=_config_check)

    prepare = commands.add_parser("prepare", help="prepare line datasets")
    prepare_commands = prepare.add_subparsers(dest="prepare_command", required=True, metavar="COMMAND")
    page_xml = prepare_commands.add_parser(
        "page-xml", help="crop lines from page images annotated with PAGE XML (or ALTO)"
    )
    page_xml.add_argument(
        "inputs", nargs="+", help="PAGE XML or ALTO files, directories (recursive) or glob patterns"
    )
    page_xml.add_argument("--images", help="directory of page images (default: next to each XML file)")
    _add_prepare_options(page_xml)
    page_xml.set_defaults(handler=_prepare)
    lines = prepare_commands.add_parser(
        "lines", help="import cropped line images from line lists ('<image> <transcription>' per line)"
    )
    lines.add_argument("inputs", nargs="+", help="line list files")
    images = lines.add_mutually_exclusive_group(required=True)
    images.add_argument("--images", help="directory the image paths in the lists are relative to")
    images.add_argument(
        "--images-lmdb",
        metavar="LMDB",
        help="legacy PERO image LMDB whose keys are the image names in the lists",
    )
    _add_prepare_options(lines)
    lines.set_defaults(handler=_prepare)
    _add_data_commands(commands)
    _add_evaluate_commands(commands)
    _add_model_commands(commands)
    _add_train_command(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Batches sorted by width grow step by step; without expandable segments the CUDA caching allocator
    # reserves a new segment for each slightly larger size and can fill the GPU with unused cache. Set
    # before torch initializes CUDA; an explicit user setting wins.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return int(args.handler(args))
    except ConfigError as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
