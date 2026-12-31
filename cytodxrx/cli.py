"""The command line: a thin layer over the library.

Run ``cytodxrx --help`` for the commands.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cytodxrx import __version__
from cytodxrx.atomic_files import staging_folder
from cytodxrx.discover import discover_corrections
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import (
    describe_inspection,
    inspect_experiment,
    write_inspection,
)
from cytodxrx.plan.apply import (
    apply_correction_plan,
    apply_correction_plan_to_parquet,
    check_output_is_not_input,
    publish_with_provenance,
)
from cytodxrx.profiles_io import read_profiles


def _inspect(arguments: argparse.Namespace) -> int:
    """Run ``cytodxrx inspect``: write the inspection and print a summary."""
    experiment_file = read_experiment_file(arguments.experiment_file)
    summary = inspect_experiment(experiment_file)
    output = arguments.output or experiment_file.path.with_name("inspection.json")
    write_inspection(summary, output)
    sys.stdout.write(describe_inspection(summary))
    sys.stdout.write(f"\nwrote {output}\n")
    return 0


def _discover(arguments: argparse.Namespace) -> int:
    """Run ``cytodxrx discover``: write the plan, tables and report, list entries."""
    experiment_file = read_experiment_file(arguments.experiment_file)
    output_dir = arguments.output_dir or experiment_file.path.with_name("cytodxrx")
    result = discover_corrections(
        experiment_file,
        output_dir,
        include=tuple(arguments.include),
        exclude=tuple(arguments.exclude),
    )
    for entry in result.plan.entries:
        found = "found" if entry.found else "not found"
        sys.stdout.write(
            f"{entry.technical_artifact:<24} {found:<10} "
            f"p = {entry.evidence['p_value']:<7.3g} {entry.identifiability:<17} "
            f"{entry.status}\n"
        )
    sys.stdout.write(
        f"\nwrote {result.plan_path} and {result.run_dir / 'report.html'}\n"
        "read the report, set each status to approved or rejected, set "
        "acknowledged_assumptions: true for each approved under_assumption entry, "
        "then run apply\n"
    )
    return 0


def _is_csv_output(path: Path) -> bool:
    """Return whether ``path`` ends in ``.csv`` or ``.csv.gz`` (case-insensitive)."""
    suffixes = [suffix.lower() for suffix in path.suffixes]
    return suffixes[-1:] == [".csv"] or suffixes[-2:] == [".csv", ".gz"]


def _apply(arguments: argparse.Namespace) -> int:
    """Run ``cytodxrx apply``: write the corrected profiles and their provenance.

    Both are staged and then published together (`publish_with_provenance`), so
    a provenance file never sits beside output it does not describe, as long as
    one apply at a time writes to that output. The output is staged under its
    own name, so pandas picks the compression of ``.csv.gz`` from it.
    """
    output = Path(arguments.output)
    is_parquet_output = output.suffix.lower() == ".parquet"
    if not is_parquet_output and not _is_csv_output(output):
        msg = f"{output.name}: output must be a .parquet, .csv or .csv.gz file"
        raise ValueError(msg)
    inputs = [Path(path) for path in arguments.profiles]
    for input_path in inputs:
        check_output_is_not_input(input_path, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = (
        len(inputs) == 1
        and inputs[0].suffix.lower() == ".parquet"
        and is_parquet_output
    )
    with staging_folder(output) as staged:
        if stream:
            provenance = apply_correction_plan_to_parquet(
                arguments.correction_plan, inputs[0], staged
            )
        else:
            corrected, provenance = apply_correction_plan(
                arguments.correction_plan, read_profiles(inputs)
            )
            if is_parquet_output:
                corrected.to_parquet(staged, index=False)
            else:
                corrected.to_csv(staged, index=False)
            provenance["rows"] = len(corrected)
        provenance_path = publish_with_provenance(staged, provenance, output)
    applied = [entry["technical_artifact"] for entry in provenance["applied"]]
    sys.stdout.write(
        f"applied {', '.join(applied) or 'no correction'} "
        f"to {provenance['rows']} rows\n"
        f"wrote {output} and {provenance_path}\n"
    )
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

    discover = commands.add_parser(
        "discover", help="test for each artifact, fit corrections, write a plan"
    )
    discover.add_argument("experiment_file", type=Path, help="the experiment YAML file")
    discover.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "the folder that holds the runs; each run writes into a new folder in"
            " it (default: a cytodxrx folder next to the experiment file)"
        ),
    )
    discover.add_argument(
        "--include",
        action="append",
        default=[],
        help="apply this correction even if its test does not find it (repeatable)",
    )
    discover.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="do not test or fit this correction (repeatable)",
    )
    discover.set_defaults(run=_discover)

    apply = commands.add_parser(
        "apply", help="add the approved corrections to well or cell profiles"
    )
    apply.add_argument("correction_plan", type=Path, help="the correction plan file")
    apply.add_argument("profiles", nargs="+", help="parquet or CSV profile files")
    apply.add_argument(
        "--output", required=True, help="the corrected file (.parquet or .csv)"
    )
    apply.set_defaults(run=_apply)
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
