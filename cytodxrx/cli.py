"""The command line: a thin layer over the library.

Run ``cytodxrx --help`` for the commands.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cytodxrx import __version__
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import (
    describe_inspection,
    inspect_experiment,
    write_inspection,
)


def _inspect(arguments: argparse.Namespace) -> int:
    experiment_file = read_experiment_file(arguments.experiment_file)
    summary = inspect_experiment(experiment_file)
    output = arguments.output or experiment_file.path.with_name("inspection.json")
    write_inspection(summary, output)
    sys.stdout.write(describe_inspection(summary))
    sys.stdout.write(f"\nwrote {output}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the parser of the command line.

    Returns
    -------
    argparse.ArgumentParser
        The parser, with one subcommand per step.
    """
    parser = argparse.ArgumentParser(
        prog="cytodxrx",
        description="Diagnose and correct technical artifacts in image-based profiles.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="report what the plate design can separate from biology"
    )
    inspect.add_argument("experiment_file", type=Path, help="the experiment YAML file")
    inspect.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "the JSON summary to write "
            "(default: inspection.json next to the experiment file)"
        ),
    )
    inspect.set_defaults(run=_inspect)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments, without the program name; by default those of the process.

    Returns
    -------
    int
        The exit status: 0 on success.
    """
    arguments = build_parser().parse_args(argv)
    return arguments.run(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
