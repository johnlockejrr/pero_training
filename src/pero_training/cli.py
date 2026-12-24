"""Command-line interface: ``pero-training <command>``.

Commands are added here as the features behind them are implemented (data preparation, training,
evaluation, export); see the roadmap issue #1.
"""

from __future__ import annotations

import argparse
import sys

from pero_training import __version__
from pero_training.config import ConfigError, dump_config, load_config


def _config_check(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.override)
    sys.stdout.write(dump_config(config))
    return 0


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except ConfigError as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
