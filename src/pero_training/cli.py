"""Command-line interface: ``pero-training <command>``.

Commands are added here as the features behind them are implemented (data preparation, training,
evaluation, export); see the roadmap issue #1.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from pero_training import __version__
from pero_training.config import ConfigError, dump_config, load_config


def _config_check(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.override)
    sys.stdout.write(dump_config(config))
    return 0


def _prepare(args: argparse.Namespace) -> int:
    # Imported here so that commands that do not prepare data do not load OpenCV.
    from pero_training.data.directory import DirectoryDatasetWriter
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
            "source": args.source,
            "document_pattern": args.document_pattern,
            "split": args.split,
            "keep_empty": args.keep_empty,
            "crop": config.crop.model_dump(mode="json") if args.prepare_command == "page-xml" else None,
        }
        writer = DirectoryDatasetWriter(args.output, args.image_format, args.resume, settings)
        if args.prepare_command == "page-xml":
            run = prepare_page_xml(
                args.inputs, writer, config.crop, grouping, args.images, args.workers, args.keep_empty
            )
        else:
            run = prepare_line_lists(
                args.inputs, args.images, writer, grouping, args.workers, args.keep_empty
            )
    except (PreparationError, FileExistsError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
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
    sys.stdout.write(json.dumps(totals, ensure_ascii=False, indent=2) + "\n")
    return 0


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
    parser.add_argument("--source", help="source/dataset name stored with every record")
    parser.add_argument(
        "--document-pattern",
        metavar="REGEX",
        help="regex on the page (or line) ID whose group 1 is the document ID; default: the page ID",
    )
    parser.add_argument("--split", metavar="SPEC", help="split documents, e.g. train=0.9,val=0.05,test=0.05")
    parser.add_argument("--image-format", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--workers", type=int, default=0, help="parallel worker processes (0 = none)")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted preparation")
    parser.add_argument("--keep-empty", action="store_true", help="keep lines with empty transcriptions")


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
        "page-xml", help="crop lines from page images annotated with PAGE XML"
    )
    page_xml.add_argument(
        "inputs", nargs="+", help="PAGE XML files, directories (recursive) or glob patterns"
    )
    page_xml.add_argument("--images", help="directory of page images (default: next to each XML file)")
    _add_prepare_options(page_xml)
    page_xml.set_defaults(handler=_prepare)
    lines = prepare_commands.add_parser(
        "lines", help="import cropped line images from line lists ('<image> <transcription>' per line)"
    )
    lines.add_argument("inputs", nargs="+", help="line list files")
    lines.add_argument(
        "--images", required=True, help="directory the image paths in the lists are relative to"
    )
    _add_prepare_options(lines)
    lines.set_defaults(handler=_prepare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return int(args.handler(args))
    except ConfigError as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
