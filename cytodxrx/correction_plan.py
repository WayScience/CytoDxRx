"""The correction plan file: what discover found, and what a person approved.

`discover` writes the plan, a person changes the ``status`` of entries to
``approved`` or ``rejected``, and `apply` uses only the approved entries.
The format is described in the docs (``plan-file.md``).

Rules that `read_correction_plan` enforces:

- Unknown keys are an error, so a typo cannot silently change what is applied.
- A status is ``proposed``, ``approved`` or ``rejected``.
- An entry that is ``not_identifiable`` cannot be approved.
- Each correction was fitted after some others were applied (its
  ``applied_before``); it can be approved only if exactly the approved entries
  that come before it in the correction order are those.
  Otherwise its table does not fit the approved corrections, and discover must
  be run again with that choice.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cytodxrx.correction_registry import CORRECTION_ORDER

FORMAT_VERSION = 1
STATUSES = ("proposed", "approved", "rejected")
GRADES = ("by_design", "under_assumption", "not_identifiable")

_PLAN_KEYS = {
    "cytodxrx_plan",
    "software_version",
    "experiment_file",
    "experiment",
    "decision_rules",
    "entries",
}
_EXPERIMENT_KEYS = {"plate_format", "plates", "wells", "features"}
_ENTRY_KEYS = {
    "technical_artifact",
    "status",
    "found",
    "identifiability",
    "assumptions",
    "applied_before",
    "evidence",
    "correction_table",
    "notes",
}
_EVIDENCE_KEYS = {
    "statistic",
    "null_mean",
    "p_value",
    "n_permutations",
    "description",
    "tested",
}
_TABLE_KEYS = {"path", "sha256", "corrected_features"}


class CorrectionPlanError(ValueError):
    """A correction plan file is malformed or approves an inconsistent set."""


@dataclass
class PlanEntry:
    """One technical artifact in a correction plan.

    Attributes
    ----------
    technical_artifact : str
        The artifact, such as ``tilt``.
    status : str
        ``proposed``, ``approved`` or ``rejected``.
    found : bool
        Whether the detection test found the artifact.
    identifiability : str
        The grade of the artifact for the design.
    assumptions : list of str
        What the grade relies on.
    applied_before : list of str
        The corrections applied before this one was tested and fitted.
    evidence : dict
        The detection test: ``statistic``, ``null_mean``, ``p_value``,
        ``n_permutations``, ``description`` and ``tested``.
    correction_table : dict or None
        ``path`` (relative to the plan), ``sha256`` and ``corrected_features``;
        None when the artifact could not be fitted.
    notes : list of str
        What a person should know.
    """

    technical_artifact: str
    status: str
    found: bool
    identifiability: str
    assumptions: list[str]
    applied_before: list[str]
    evidence: dict
    correction_table: dict | None
    notes: list[str] = field(default_factory=list)


@dataclass
class CorrectionPlan:
    """A correction plan.

    Attributes
    ----------
    software_version : str
        The version of CytoDxRx that wrote the plan.
    experiment_file : str
        The experiment file, relative to the plan.
    experiment : dict
        ``plate_format``, ``plates``, ``wells`` and ``features``.
    decision_rules : dict
        The numbers the decisions used.
    entries : list of PlanEntry
        One per tested artifact, in the correction order.
    """

    software_version: str
    experiment_file: str
    experiment: dict
    decision_rules: dict
    entries: list[PlanEntry]

    def approved(self) -> list[PlanEntry]:
        """Return the approved entries, in the correction order.

        Returns
        -------
        list of PlanEntry
            The entries with status ``approved``.
        """
        return [entry for entry in self.entries if entry.status == "approved"]


def _check_keys(table: object, allowed: set[str], what: str) -> dict:
    """Return ``table`` if it is a mapping with exactly the allowed keys."""
    if not isinstance(table, dict):
        msg = f"{what} must be a mapping"
        raise CorrectionPlanError(msg)
    unknown = sorted(set(table) - allowed)
    missing = sorted(allowed - set(table))
    if unknown:
        msg = f"{what} has unknown keys {unknown}"
        raise CorrectionPlanError(msg)
    if missing:
        msg = f"{what} is missing {missing}"
        raise CorrectionPlanError(msg)
    return table


def check_correction_plan(plan: CorrectionPlan) -> None:
    """Check the rules of a correction plan.

    Parameters
    ----------
    plan : CorrectionPlan
        The plan.

    Raises
    ------
    CorrectionPlanError
        If a status, grade or artifact is unknown, an artifact appears twice or
        out of order, a not-identifiable or unfitted entry is approved, or an
        approved entry was fitted after a different set of corrections than the
        approved ones before it.
    """
    names = [entry.technical_artifact for entry in plan.entries]
    unknown = [name for name in names if name not in CORRECTION_ORDER]
    if unknown:
        msg = f"unknown technical artifacts {unknown}"
        raise CorrectionPlanError(msg)
    if names != [name for name in CORRECTION_ORDER if name in names] or len(
        set(names)
    ) != len(names):
        msg = f"entries must appear once each, in the order {list(CORRECTION_ORDER)}"
        raise CorrectionPlanError(msg)
    approved_so_far: list[str] = []
    for entry in plan.entries:
        name = entry.technical_artifact
        if entry.status not in STATUSES:
            msg = f"{name}: status {entry.status!r} is not one of {list(STATUSES)}"
            raise CorrectionPlanError(msg)
        if entry.identifiability not in GRADES:
            grade = entry.identifiability
            msg = f"{name}: identifiability {grade!r} is not one of {list(GRADES)}"
            raise CorrectionPlanError(msg)
        if entry.status == "approved":
            if entry.identifiability == "not_identifiable":
                msg = (
                    f"{name} is not identifiable in this design and cannot be approved"
                )
                raise CorrectionPlanError(msg)
            if entry.correction_table is None:
                msg = f"{name} was not fitted and cannot be approved"
                raise CorrectionPlanError(msg)
            if list(entry.applied_before) != approved_so_far:
                fitted_after = list(entry.applied_before) or "no correction"
                approved_before = approved_so_far or "none"
                msg = (
                    f"{name} was fitted after {fitted_after}, but the approved "
                    f"corrections before it are {approved_before}; "
                    "run discover again with this choice (--include or --exclude)"
                )
                raise CorrectionPlanError(msg)
            approved_so_far.append(name)


def _entry_from_dict(raw: object) -> PlanEntry:
    """Build one plan entry from parsed YAML, checking its keys."""
    table = _check_keys(raw, _ENTRY_KEYS, "an entry")
    name = table["technical_artifact"]
    _check_keys(table["evidence"], _EVIDENCE_KEYS, f"the evidence of {name}")
    if table["correction_table"] is not None:
        _check_keys(
            table["correction_table"], _TABLE_KEYS, f"the correction table of {name}"
        )
    return PlanEntry(
        technical_artifact=str(name),
        status=str(table["status"]),
        found=bool(table["found"]),
        identifiability=str(table["identifiability"]),
        assumptions=list(table["assumptions"] or []),
        applied_before=list(table["applied_before"] or []),
        evidence=dict(table["evidence"]),
        correction_table=None
        if table["correction_table"] is None
        else dict(table["correction_table"]),
        notes=list(table["notes"] or []),
    )


def correction_plan_from_dict(raw: object) -> CorrectionPlan:
    """Build and check a correction plan from parsed YAML.

    Parameters
    ----------
    raw : object
        The parsed file.

    Returns
    -------
    CorrectionPlan
        The plan.

    Raises
    ------
    CorrectionPlanError
        If the plan breaks a rule; see `check_correction_plan`.
    """
    table = _check_keys(raw, _PLAN_KEYS, "the correction plan")
    if table["cytodxrx_plan"] != FORMAT_VERSION:
        msg = f"correction plan version {table['cytodxrx_plan']!r} is not supported"
        raise CorrectionPlanError(msg)
    _check_keys(table["experiment"], _EXPERIMENT_KEYS, "experiment")
    if not isinstance(table["entries"], list):
        msg = "entries must be a list"
        raise CorrectionPlanError(msg)
    plan = CorrectionPlan(
        software_version=str(table["software_version"]),
        experiment_file=str(table["experiment_file"]),
        experiment=dict(table["experiment"]),
        decision_rules=dict(table["decision_rules"]),
        entries=[_entry_from_dict(entry) for entry in table["entries"]],
    )
    check_correction_plan(plan)
    return plan


def correction_plan_to_dict(plan: CorrectionPlan) -> dict:
    """Turn a correction plan into plain data for YAML.

    Parameters
    ----------
    plan : CorrectionPlan
        The plan.

    Returns
    -------
    dict
        The plan, with the keys in the documented order.
    """
    return {
        "cytodxrx_plan": FORMAT_VERSION,
        "software_version": plan.software_version,
        "experiment_file": plan.experiment_file,
        "experiment": plan.experiment,
        "decision_rules": plan.decision_rules,
        "entries": [
            {
                "technical_artifact": entry.technical_artifact,
                "status": entry.status,
                "found": entry.found,
                "identifiability": entry.identifiability,
                "assumptions": entry.assumptions,
                "applied_before": entry.applied_before,
                "evidence": entry.evidence,
                "correction_table": entry.correction_table,
                "notes": entry.notes,
            }
            for entry in plan.entries
        ],
    }


def write_correction_plan(plan: CorrectionPlan, path: str | Path) -> None:
    """Check and write a correction plan as YAML.

    Parameters
    ----------
    plan : CorrectionPlan
        The plan.
    path : str or pathlib.Path
        The file to write.
    """
    check_correction_plan(plan)
    header = (
        "# CytoDxRx correction plan. Change only the status of an entry: proposed,\n"
        "# approved or rejected. apply uses only the approved entries.\n"
    )
    Path(path).write_text(
        header
        + yaml.safe_dump(correction_plan_to_dict(plan), sort_keys=False, width=88)
    )


def read_correction_plan(path: str | Path) -> CorrectionPlan:
    """Read and check a correction plan.

    Parameters
    ----------
    path : str or pathlib.Path
        The YAML file.

    Returns
    -------
    CorrectionPlan
        The plan.

    Raises
    ------
    CorrectionPlanError
        If the plan breaks a rule; see `check_correction_plan`.
    """
    return correction_plan_from_dict(yaml.safe_load(Path(path).read_text()))
