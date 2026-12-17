"""The discover step: test for each artifact, fit corrections, write a plan.

`discover_corrections` reads the experiment file and the profiles, grades the
design (as inspect does), runs every correction in order, and writes:

- ``correction_plan.yaml``: one entry per artifact, for a person to approve;
- ``corrections/<run_id>/<artifact>.parquet``: the correction table of each
  fitted artifact;
- ``inspection.json``: the inspection of the design;
- ``report.html``: the report a person reads before approving.

Each run has its own ``run_id``, written in the plan and shown in the report.
A run writes its tables to a folder of its own and stages the report, the
inspection and the plan; only when all are written does it move them into
place, the plan last. A run that stops early leaves the previous plan, its
tables and its report as they were. A complete run deletes the tables of
earlier runs. A run holds a lock on the folder (``.cytodxrx-discover.lock``)
from start to end, so a second run into the same folder stops at once instead
of deleting the tables of the first.

A correction is applied before the next one is fitted, and proposed in the plan,
when its test finds the artifact and the design can separate it from biology.
"""

import os
import re
import secrets
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cytodxrx import __version__
from cytodxrx.atomic_files import exclusive_lock, staging_path
from cytodxrx.correction import Evidence
from cytodxrx.correction_pipeline import CorrectionRun, found, run_corrections
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.correction_table import write_correction_table
from cytodxrx.decision_rules import N_PERMUTATIONS, SIGNIFICANCE_LEVEL
from cytodxrx.design import PLATE
from cytodxrx.experiment_file import ExperimentFile
from cytodxrx.inspect_design import (
    experiment_from_file,
    inspect_experiment,
    kinds_of_cells,
    write_inspection,
)
from cytodxrx.plan.correction_plan import (
    CorrectionPlan,
    CorrectionPlanError,
    PlanEntry,
    read_correction_plan,
    write_correction_plan,
)
from cytodxrx.profiles_io import read_profiles
from cytodxrx.report import write_report

CELL_COUNT_ASSUMPTIONS = {
    "none": [],
    "technical": [
        "the cell count that a well's plate and position predict is technical, and "
        "the slopes fitted on control wells apply to every well"
    ],
    "observed": [
        "a compound's effect on cell number is not biology of interest, and the "
        "slopes fitted on control wells apply to every well"
    ],
}


_RUN_ID_PATTERN = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
"""A run identifier: the UTC time the run started and 8 random hex digits."""
TABLE_FOLDER = "corrections"
LOCK_FILE = ".cytodxrx-discover.lock"
PLAN_FILE = "correction_plan.yaml"


@dataclass
class DiscoveryResult:
    """What `discover_corrections` produced.

    Attributes
    ----------
    plan : cytodxrx.plan.correction_plan.CorrectionPlan
        The correction plan.
    run : cytodxrx.correction_pipeline.CorrectionRun
        The detection and the fits.
    inspection : dict
        The inspection of the design.
    profiles : pandas.DataFrame
        The profiles that were read.
    output_dir : pathlib.Path
        Where the files were written.
    """

    plan: CorrectionPlan
    run: CorrectionRun
    inspection: dict
    profiles: pd.DataFrame
    output_dir: Path


def _grades(
    inspection: dict, cell_count_adjustment: str
) -> dict[str, tuple[str, list[str]]]:
    """Return the grade and assumptions of each correctable artifact.

    The cell count is graded like the tilt in ``technical`` mode, since it rests
    on the same comparison of positions; in ``observed`` mode it is under an
    assumption that the analyst accepts by choosing that mode; in ``none`` mode it
    takes the tilt's grade too, but is never fitted.
    """
    grades = {
        entry["technical_artifact"]: (
            entry["identifiability"],
            [entry["assumption"]] if entry["assumption"] else [],
        )
        for entry in inspection["identifiability"]["weakest"]
    }
    if cell_count_adjustment == "observed":
        cell_count_grade = "under_assumption"
    else:
        cell_count_grade = grades["tilt"][0]
    grades["cell_count"] = (
        cell_count_grade,
        CELL_COUNT_ASSUMPTIONS[cell_count_adjustment],
    )
    return grades


def _evidence_dict(evidence: Evidence) -> dict:
    """Turn evidence into plain values for the YAML plan."""
    return {
        "statistic": float(evidence.statistic),
        "null_mean": float(evidence.null_mean),
        "p_value": float(evidence.p_value),
        "n_permutations": int(evidence.n_permutations),
        "description": evidence.description,
        "tested": bool(evidence.tested),
    }


def _new_run_id() -> str:
    """Return a new run identifier, such as ``20261217T153045Z-1a2b3c4d``."""
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"


def _delete_other_runs(output_dir: Path, run_id: str) -> None:
    """Delete the table folders of runs other than ``run_id``."""
    tables = output_dir / TABLE_FOLDER
    if not tables.is_dir():
        return
    for folder in tables.iterdir():
        if (
            folder.is_dir()
            and folder.name != run_id
            and _RUN_ID_PATTERN.fullmatch(folder.name)
        ):
            shutil.rmtree(folder)


def _published_run_id(output_dir: Path) -> str | None:
    """Return the run_id of the plan in ``output_dir``; None if there is none."""
    try:
        return read_correction_plan(output_dir / PLAN_FILE).run_id
    except (OSError, CorrectionPlanError):
        return None


def _relative(path: Path, start: Path) -> str:
    """Return ``path`` relative to ``start`` if possible, else absolute."""
    try:
        return Path(path).resolve().relative_to(start.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(Path(path).resolve(), start.resolve())).as_posix()


def discover_corrections(
    experiment_file: ExperimentFile,
    output_dir: str | Path,
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
) -> DiscoveryResult:
    """Test for each artifact, fit the corrections, and write the plan.

    Parameters
    ----------
    experiment_file : cytodxrx.experiment_file.ExperimentFile
        The experiment file; it must name the profiles.
    output_dir : str or pathlib.Path
        The folder to write into; it is created if needed.
    include : tuple of str, optional
        Artifacts to apply and propose even if their test does not find them
        (they must still be identifiable).
    exclude : tuple of str, optional
        Artifacts not to test or fit.

    Returns
    -------
    DiscoveryResult
        The plan, the run, the inspection and the profiles.

    Raises
    ------
    ValueError
        If an artifact in ``include`` or ``exclude`` is unknown.
    cytodxrx.atomic_files.FolderInUseError
        If another discover run is writing to ``output_dir``.
    """
    unknown = sorted((set(include) | set(exclude)) - set(CORRECTION_ORDER))
    if unknown:
        msg = (
            f"unknown artifacts {unknown}; the corrections are {list(CORRECTION_ORDER)}"
        )
        raise ValueError(msg)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output_dir / LOCK_FILE, f"the folder {output_dir}"):
        run_id = _new_run_id()
        try:
            result = _discover(
                experiment_file, output_dir, run_id, include=include, exclude=exclude
            )
        except BaseException:
            # a run whose plan was not published leaves nothing of its own
            # behind; one whose plan was keeps its tables
            if _published_run_id(output_dir) != run_id:
                shutil.rmtree(output_dir / TABLE_FOLDER / run_id, ignore_errors=True)
            raise
        _delete_other_runs(output_dir, run_id)
    return result


def _discover(
    experiment_file: ExperimentFile,
    output_dir: Path,
    run_id: str,
    *,
    include: tuple[str, ...],
    exclude: tuple[str, ...],
) -> DiscoveryResult:
    """Run discover as `discover_corrections` describes, for one run."""
    run_tables = output_dir / TABLE_FOLDER / run_id
    experiment = experiment_from_file(experiment_file)
    profiles = read_profiles(experiment_file.profiles)
    features = experiment.check_profiles(profiles)
    count_column = experiment_file.cell_count_column
    features = [feature for feature in features if feature != count_column]
    inspection = inspect_experiment(experiment_file)
    cell_count_adjustment = experiment_file.cell_count_adjustment
    grades = _grades(inspection, cell_count_adjustment)

    artifacts = [name for name in CORRECTION_ORDER if name not in exclude]
    skipped_notes: dict[str, str] = {}
    if count_column is None and "cell_count" in artifacts:
        artifacts.remove("cell_count")
        skipped_notes["cell_count"] = (
            "not tested: the experiment file names no cell count column"
        )

    def apply_when(name: str, evidence: Evidence) -> bool:
        """Apply an identifiable artifact when its test finds it or it is included."""
        identifiable = grades[name][0] != "not_identifiable"
        return identifiable and (found(evidence) or name in include)

    run = run_corrections(
        profiles,
        experiment,
        features,
        artifacts,
        cell_count_column=count_column,
        apply_when=apply_when,
        correction_options={"cell_count": {"mode": cell_count_adjustment}},
        # the corrections compare only wells of one kind of cells, the kinds
        # that inspect graded the design with
        kind_by_well=kinds_of_cells(experiment_file),
    )

    entries = []
    for result in run.results:
        name = result.technical_artifact
        grade, assumptions = grades[name]
        table = None
        if result.shift is not None:
            path = run_tables / f"{name}.parquet"
            checksum = write_correction_table(run.correction_table(name), path)
            relative = path.relative_to(output_dir)
            table = {
                "path": relative.as_posix(),
                "sha256": checksum,
                "corrected_features": int(result.corrected_features.sum()),
            }
        status = "proposed" if result.applied and table is not None else "rejected"
        notes = list(result.notes)
        if name in include and not found(result.evidence):
            notes.append("included on request although its test did not find it")
        if grade == "not_identifiable":
            notes.append("the design cannot separate this artifact from biology")
        entries.append(
            PlanEntry(
                technical_artifact=name,
                status=status,
                found=found(result.evidence),
                identifiability=grade,
                assumptions=assumptions,
                applied_before=list(result.applied_before),
                evidence=_evidence_dict(result.evidence),
                correction_table=table,
                notes=notes,
            )
        )

    plan = CorrectionPlan(
        software_version=__version__,
        experiment_file=_relative(experiment_file.path, output_dir),
        experiment={
            "plate_format": [
                experiment.plate_format.n_rows,
                experiment.plate_format.n_columns,
            ],
            "plates": sorted(profiles[PLATE].unique().tolist()),
            "wells": len(profiles),
            "features": len(features),
        },
        decision_rules={
            "significance_level": SIGNIFICANCE_LEVEL,
            "n_permutations": N_PERMUTATIONS,
            "cell_count_adjustment": cell_count_adjustment,
            "skipped": skipped_notes,
        },
        entries=entries,
        run_id=run_id,
    )
    result = DiscoveryResult(plan, run, inspection, profiles, output_dir)
    # stage the report, the inspection and the plan, then move them into place
    # in that order: the plan is what a person approves, so it comes last
    staged = {}
    try:
        for name, write in (
            ("report.html", lambda path: write_report(result, path)),
            ("inspection.json", lambda path: write_inspection(inspection, path)),
            (PLAN_FILE, lambda path: write_correction_plan(plan, path)),
        ):
            staged[name] = staging_path(output_dir / name)
            write(staged[name])
        for name, path in staged.items():
            os.replace(path, output_dir / name)
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)
    return result
