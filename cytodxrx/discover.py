"""The discover step: test for each artifact, fit corrections, write a plan.

`discover_corrections` reads the experiment file and the profiles, grades the
design (as inspect does), runs every correction in order, and writes:

- ``correction_plan.yaml``: one entry per artifact, for a person to approve;
- ``corrections/<artifact>.parquet``: the correction table of each fitted artifact;
- ``inspection.json``: the inspection of the design;
- ``report.html``: the report a person reads before approving.

A correction is applied before the next one is fitted, and proposed in the plan,
when its test finds the artifact and the design can separate it from biology.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cytodxrx import __version__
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
    PlanEntry,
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
    """
    unknown = sorted((set(include) | set(exclude)) - set(CORRECTION_ORDER))
    if unknown:
        msg = (
            f"unknown artifacts {unknown}; the corrections are {list(CORRECTION_ORDER)}"
        )
        raise ValueError(msg)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
            relative = Path("corrections") / f"{name}.parquet"
            checksum = write_correction_table(
                run.correction_table(name), output_dir / relative
            )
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
    )
    write_correction_plan(plan, output_dir / "correction_plan.yaml")
    write_inspection(inspection, output_dir / "inspection.json")
    result = DiscoveryResult(plan, run, inspection, profiles, output_dir)
    write_report(result, output_dir / "report.html")
    return result
