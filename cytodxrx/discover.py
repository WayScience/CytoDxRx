"""The discover step: test for each artifact, fit corrections, write a plan.

`discover_corrections` reads the experiment file and the profiles, grades the
design (as inspect does), runs every correction in order, and writes into a new
folder of its own, ``<output_dir>/<run_id>/``:

- ``corrections/<artifact>.parquet``: the correction table of each fitted
  artifact;
- ``inspection.json``: the inspection of the design;
- ``report.html``: the report a person reads before approving;
- ``correction_plan.yaml``: one entry per artifact, for a person to approve.

Each run has its own ``run_id``: the time it started and a random part, written
in the plan and shown in the report. A run never replaces or deletes a file
outside its folder, so a plan a person has edited is kept when discover runs
again, and two runs into the same output folder do not meet. The plan is
written last, in one step, so a run folder without a plan is a run that is
still going or that stopped early; once no discover is running, it can be
deleted. Old runs are kept until a person deletes them.

A correction is applied before the next one is fitted, and proposed in the plan,
when its test finds the artifact and the design can separate it from biology.
After the last correction, every test runs again on the corrected values, and
pairs of wells are compared before and after, for the report's checks.
"""

import hashlib
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cytodxrx import __version__
from cytodxrx.correction import Evidence
from cytodxrx.correction_pipeline import CorrectionRun, found, run_corrections
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.correction_table import write_correction_table
from cytodxrx.decision_rules import N_PERMUTATIONS, SIGNIFICANCE_LEVEL
from cytodxrx.design import PLATE, PLATEMAP
from cytodxrx.experiment_file import ExperimentFile, select_features
from cytodxrx.inspect_design import (
    experiment_from_file,
    inspect_experiment,
    kinds_of_cells,
    write_inspection,
)
from cytodxrx.plan.correction_plan import (
    CorrectionPlan,
    PlanEntry,
    plan_integrity_hash,
    write_correction_plan,
)
from cytodxrx.profiles_io import read_profiles
from cytodxrx.replicate_check import replicate_check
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


TABLE_FOLDER = "corrections"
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
    run_dir : pathlib.Path
        The run's own folder, ``<output_dir>/<run_id>``, where the files were
        written.
    replicates : pandas.DataFrame
        How alike pairs of compound wells are before and after the applied
        corrections; see `cytodxrx.replicate_check.replicate_check`.
    """

    plan: CorrectionPlan
    run: CorrectionRun
    inspection: dict
    profiles: pd.DataFrame
    run_dir: Path
    replicates: pd.DataFrame

    @property
    def plan_path(self) -> Path:
        """The correction plan file of the run, to edit and pass to apply."""
        return self.run_dir / PLAN_FILE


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
        The folder that holds the runs; it is created if needed. The run writes
        into a new folder in it, named by its ``run_id``.
    include : tuple of str, optional
        Artifacts to apply and propose even if their test does not find them
        (they must still be identifiable).
    exclude : tuple of str, optional
        Artifacts not to test or fit.

    Returns
    -------
    DiscoveryResult
        The plan, the run, the inspection, the profiles and the run's folder.

    Raises
    ------
    ValueError
        If an artifact in ``include`` or ``exclude`` is unknown.
    """
    unknown = sorted((set(include) | set(exclude)) - set(CORRECTION_ORDER))
    if unknown:
        msg = (
            f"unknown artifacts {unknown}; the corrections are {list(CORRECTION_ORDER)}"
        )
        raise ValueError(msg)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = _new_run_id()
    run_dir = output_dir / run_id
    # a new folder, never an existing one: the random part makes two runs that
    # start in the same second differ, and mkdir refuses a folder that exists
    run_dir.mkdir()
    return _discover(experiment_file, run_dir, run_id, include=include, exclude=exclude)


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_fingerprint(
    experiment_file: ExperimentFile, platemap_names: list[str]
) -> dict[str, object]:
    """Return SHA-256 digests of the inputs that discover read."""
    platemap_hashes: dict[str, str] = {}
    for name in sorted(set(platemap_names)):
        for candidate in (
            experiment_file.platemap_dir / name,
            experiment_file.platemap_dir / f"{name}.csv",
        ):
            if candidate.is_file():
                key = candidate.relative_to(experiment_file.platemap_dir).as_posix()
                platemap_hashes[key] = _sha256_file(candidate)
                break
    return {
        "experiment_file": _sha256_file(experiment_file.path),
        "barcode_file": _sha256_file(experiment_file.barcode_file),
        "platemaps": platemap_hashes,
        "profiles": {
            _relative(path, experiment_file.path.parent): _sha256_file(path)
            for path in experiment_file.profiles
        },
    }


def _discover(
    experiment_file: ExperimentFile,
    run_dir: Path,
    run_id: str,
    *,
    include: tuple[str, ...],
    exclude: tuple[str, ...],
) -> DiscoveryResult:
    """Run discover as `discover_corrections` describes, for one run."""
    run_tables = run_dir / TABLE_FOLDER
    experiment = experiment_from_file(experiment_file)
    profiles = read_profiles(experiment_file.profiles)
    features = experiment.check_profiles(profiles)
    count_column = experiment_file.cell_count_column
    features = [feature for feature in features if feature != count_column]
    features = select_features(
        features,
        include=experiment_file.features,
        exclude=experiment_file.exclude_features,
    )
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
        # every test runs again on the corrected values, for the report
        check_after=True,
    )
    original = profiles[features].to_numpy(dtype=float)
    in_use = run.context.role != "empty"
    usable = run.finite_features & (original[in_use].std(axis=0) > 0)
    replicates = replicate_check(original, run.corrected_values, run.context, usable)

    entries = []
    for artifact_result in run.results:
        name = artifact_result.technical_artifact
        grade, assumptions = grades[name]
        table = None
        if (
            artifact_result.shift is not None
            and artifact_result.corrected_features is not None
        ):
            path = run_tables / f"{name}.parquet"
            checksum = write_correction_table(run.correction_table(name, run_id), path)
            relative = path.relative_to(run_dir)
            table = {
                "path": relative.as_posix(),
                "sha256": checksum,
                "corrected_features": int(artifact_result.corrected_features.sum()),
            }
        status = (
            "proposed" if artifact_result.applied and table is not None else "rejected"
        )
        notes = list(artifact_result.notes)
        if name in include and not found(artifact_result.evidence):
            notes.append("included on request although its test did not find it")
        if grade == "not_identifiable":
            notes.append("the design cannot separate this artifact from biology")
        entries.append(
            PlanEntry(
                technical_artifact=name,
                status=status,
                found=found(artifact_result.evidence),
                identifiability=grade,
                assumptions=assumptions,
                applied_before=list(artifact_result.applied_before),
                evidence=_evidence_dict(artifact_result.evidence),
                correction_table=table,
                notes=notes,
            )
        )

    plan = CorrectionPlan(
        software_version=__version__,
        experiment_file=_relative(experiment_file.path, run_dir),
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
            **(
                {"features": list(experiment_file.features)}
                if experiment_file.features is not None
                else {}
            ),
            **(
                {"exclude_features": list(experiment_file.exclude_features)}
                if experiment_file.exclude_features
                else {}
            ),
        },
        entries=entries,
        run_id=run_id,
        input_fingerprint=_input_fingerprint(
            experiment_file, experiment.design[PLATEMAP].astype(str).tolist()
        ),
    )
    plan.plan_integrity_sha256 = plan_integrity_hash(plan)
    result = DiscoveryResult(plan, run, inspection, profiles, run_dir, replicates)
    # the plan is what a person approves, so it is written last, in one step
    write_report(result, run_dir / "report.html")
    write_inspection(inspection, run_dir / "inspection.json")
    write_correction_plan(plan, result.plan_path)
    return result
