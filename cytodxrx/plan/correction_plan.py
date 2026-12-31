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

Each discover run has a ``run_id``, written in the plan and shown in the report,
so a person can tell that the report they read belongs to the plan they edit.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cytodxrx.atomic_files import write_atomically
from cytodxrx.config_checks import check_keys, load_yaml
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.position_effect_identifiability import Identifiability

FORMAT_VERSION = 3
"""The version that is written; versions 1 and 2 are still read."""
SUPPORTED_VERSIONS = (1, 2, 3)
_RUN_ID_SINCE = 2
_INTEGRITY_SINCE = 3
STATUSES = ("proposed", "approved", "rejected")
GRADES = tuple(grade.value for grade in Identifiability)

_PLAN_KEYS = {
    "cytodxrx_plan",
    "software_version",
    "run_id",
    "experiment_file",
    "experiment",
    "input_fingerprint",
    "decision_rules",
    "entries",
    "plan_integrity_sha256",
}
_V3_PLAN_KEYS = {"input_fingerprint", "plan_integrity_sha256"}
_EXPERIMENT_KEYS = {"plate_format", "plates", "wells", "features"}
_ENTRY_KEYS = {
    "technical_artifact",
    "status",
    "found",
    "identifiability",
    "assumptions",
    "acknowledged_assumptions",
    "applied_before",
    "evidence",
    "correction_table",
    "notes",
}
_V3_ENTRY_KEYS = {"acknowledged_assumptions"}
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
    acknowledged_assumptions : bool, optional
        Whether the reviewer confirmed ``assumptions`` for an
        ``under_assumption`` entry (required for approval in version 3 plans).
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
    acknowledged_assumptions: bool = False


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
    run_id : str or None
        The discover run that wrote the plan, its tables and its report; None
        for a version 1 plan, which has none.
    input_fingerprint : dict or None
        SHA-256 digests of the experiment file, barcode table, platemaps and
        profile files read by discover; None for version 1 and 2 plans.
    plan_integrity_sha256 : str or None
        SHA-256 digest of the plan excluding ``plan_integrity_sha256``,
        ``status`` and ``acknowledged_assumptions``; None for version 1 and 2
        plans.
    """

    software_version: str
    experiment_file: str
    experiment: dict
    decision_rules: dict
    entries: list[PlanEntry]
    run_id: str | None = None
    input_fingerprint: dict | None = None
    plan_integrity_sha256: str | None = None

    def approved(self) -> list[PlanEntry]:
        """Return the approved entries, in the correction order.

        Returns
        -------
        list of PlanEntry
            The entries with status ``approved``.
        """
        return [entry for entry in self.entries if entry.status == "approved"]


def _is_v3(plan: CorrectionPlan) -> bool:
    """Return whether a plan uses version 3 integrity and acknowledgement rules."""
    return plan.input_fingerprint is not None or plan.plan_integrity_sha256 is not None


def plan_integrity_hash(plan: CorrectionPlan) -> str:
    """Return the SHA-256 digest of a plan's non-review fields.

    Covers everything in the plan except ``plan_integrity_sha256`` and each
    entry's ``status`` and ``acknowledged_assumptions``, so a reviewer may edit
    only their approval decisions.

    Parameters
    ----------
    plan : CorrectionPlan
        The plan.

    Returns
    -------
    str
        The hex SHA-256 digest.
    """
    payload = {
        "cytodxrx_plan": FORMAT_VERSION,
        "software_version": plan.software_version,
        "run_id": plan.run_id,
        "experiment_file": plan.experiment_file,
        "experiment": plan.experiment,
        "input_fingerprint": plan.input_fingerprint,
        "decision_rules": plan.decision_rules,
        "entries": [
            {
                "technical_artifact": entry.technical_artifact,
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
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _check_keys(table: object, keys: set[str], what: str) -> dict:
    """Check that a part of the plan has exactly these keys."""
    return check_keys(table, keys, set(), what, CorrectionPlanError)


def _check_approved_entry(
    entry: PlanEntry, approved_so_far: list[str], *, has_integrity: bool
) -> None:
    """Check that an approved entry may be applied after ``approved_so_far``."""
    name = entry.technical_artifact
    if entry.identifiability == "not_identifiable":
        msg = f"{name} is not identifiable in this design and cannot be approved"
        raise CorrectionPlanError(msg)
    if (
        has_integrity
        and entry.identifiability == "under_assumption"
        and not entry.acknowledged_assumptions
    ):
        msg = (
            f"{name} is identifiable under an assumption; set "
            "acknowledged_assumptions: true after reviewing its assumptions"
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
        out of order, a not-identifiable or unfitted entry is approved, an
        under-assumption entry is approved without acknowledging its
        assumptions, the integrity hash fails, or an approved entry was fitted
        after a different set of corrections than the approved ones before it.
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
    has_integrity = _is_v3(plan)
    if has_integrity and plan.run_id is None:
        msg = "a version 3 correction plan requires run_id"
        raise CorrectionPlanError(msg)
    if (
        plan.plan_integrity_sha256 is not None
        and plan.plan_integrity_sha256 != plan_integrity_hash(plan)
    ):
        msg = (
            "correction plan integrity check failed: fields other than status "
            "or acknowledged_assumptions were modified"
        )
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
            _check_approved_entry(entry, approved_so_far, has_integrity=has_integrity)
            approved_so_far.append(name)


def _string_list(value: object, what: str) -> list[str]:
    """Return a list of strings, rejecting bare strings or other scalars."""
    if value is None:
        return []
    if not isinstance(value, list):
        msg = f"{what} must be a list"
        raise CorrectionPlanError(msg)
    return [str(item) for item in value]


def _entry_from_dict(raw: object, *, has_integrity: bool = False) -> PlanEntry:
    """Build one plan entry from parsed YAML, checking its keys."""
    keys = _ENTRY_KEYS if has_integrity else _ENTRY_KEYS - _V3_ENTRY_KEYS
    table = _check_keys(raw, keys, "an entry")
    name = table["technical_artifact"]
    _check_keys(table["evidence"], _EVIDENCE_KEYS, f"the evidence of {name}")
    if table["correction_table"] is not None:
        _check_keys(
            table["correction_table"], _TABLE_KEYS, f"the correction table of {name}"
        )
    acknowledged = table.get("acknowledged_assumptions", False)
    if has_integrity and not isinstance(acknowledged, bool):
        msg = f"{name}: acknowledged_assumptions must be true or false"
        raise CorrectionPlanError(msg)
    return PlanEntry(
        technical_artifact=str(name),
        status=str(table["status"]),
        found=bool(table["found"]),
        identifiability=str(table["identifiability"]),
        assumptions=_string_list(table["assumptions"], f"assumptions of {name}"),
        applied_before=_string_list(
            table["applied_before"], f"applied_before of {name}"
        ),
        evidence=dict(table["evidence"]),
        correction_table=None
        if table["correction_table"] is None
        else dict(table["correction_table"]),
        notes=_string_list(table["notes"], f"notes of {name}"),
        acknowledged_assumptions=bool(acknowledged),
    )


def _check_experiment_meta(raw: object) -> dict:
    """Validate the ``experiment`` mapping of a correction plan."""
    experiment = _check_keys(raw, _EXPERIMENT_KEYS, "experiment")
    plate_fmt = experiment["plate_format"]
    if (
        not isinstance(plate_fmt, list | tuple)
        or len(plate_fmt) != 2  # noqa: PLR2004
        or any(isinstance(dim, bool) or not isinstance(dim, int) for dim in plate_fmt)
    ):
        msg = "experiment.plate_format must be a pair of integers [rows, columns]"
        raise CorrectionPlanError(msg)
    return dict(experiment)


def _check_v3_fields(table: dict) -> tuple[dict, str]:
    """Validate ``input_fingerprint`` and ``plan_integrity_sha256``."""
    input_fingerprint = table.get("input_fingerprint")
    integrity_sha256 = table.get("plan_integrity_sha256")
    if not isinstance(input_fingerprint, dict):
        msg = "input_fingerprint must be a mapping"
        raise CorrectionPlanError(msg)
    if not (isinstance(integrity_sha256, str) and integrity_sha256):
        msg = "plan_integrity_sha256 must be the checksum that discover wrote"
        raise CorrectionPlanError(msg)
    return dict(input_fingerprint), integrity_sha256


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
    version = raw.get("cytodxrx_plan") if isinstance(raw, dict) else None
    if isinstance(version, bool) or version not in SUPPORTED_VERSIONS:
        msg = f"correction plan version {version!r} is not supported"
        raise CorrectionPlanError(msg)
    has_run_id = version >= _RUN_ID_SINCE
    has_integrity = version >= _INTEGRITY_SINCE
    keys = set(_PLAN_KEYS)
    if not has_run_id:
        keys -= {"run_id"}
    if not has_integrity:
        keys -= _V3_PLAN_KEYS
    table = _check_keys(raw, keys, "the correction plan")
    run_id = table.get("run_id")
    if has_run_id and not (isinstance(run_id, str) and run_id):
        msg = "run_id must be the text that discover wrote"
        raise CorrectionPlanError(msg)
    input_fingerprint, integrity_sha256 = (
        _check_v3_fields(table) if has_integrity else (None, None)
    )
    experiment = _check_experiment_meta(table["experiment"])
    if not isinstance(table["decision_rules"], dict):
        msg = "decision_rules must be a mapping"
        raise CorrectionPlanError(msg)
    if not isinstance(table["entries"], list):
        msg = "entries must be a list"
        raise CorrectionPlanError(msg)
    plan = CorrectionPlan(
        software_version=str(table["software_version"]),
        experiment_file=str(table["experiment_file"]),
        experiment=experiment,
        decision_rules=dict(table["decision_rules"]),
        entries=[
            _entry_from_dict(entry, has_integrity=has_integrity)
            for entry in table["entries"]
        ],
        run_id=run_id,
        input_fingerprint=input_fingerprint,
        plan_integrity_sha256=integrity_sha256,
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
        The plan, with the keys in the documented order; a plan without a
        ``run_id`` is written as version 1, a plan with ``run_id`` and without
        ``input_fingerprint`` as version 2, and otherwise version 3.
    """
    has_integrity = _is_v3(plan)
    if plan.run_id is None:
        version = 1
    elif not has_integrity:
        version = 2
    else:
        version = FORMAT_VERSION
    run = {} if plan.run_id is None else {"run_id": plan.run_id}
    fingerprint = {"input_fingerprint": plan.input_fingerprint} if has_integrity else {}
    integrity = (
        {
            "plan_integrity_sha256": plan.plan_integrity_sha256
            or plan_integrity_hash(plan)
        }
        if has_integrity
        else {}
    )
    return {
        "cytodxrx_plan": version,
        "software_version": plan.software_version,
        **run,
        "experiment_file": plan.experiment_file,
        "experiment": plan.experiment,
        **fingerprint,
        "decision_rules": plan.decision_rules,
        "entries": [
            {
                "technical_artifact": entry.technical_artifact,
                "status": entry.status,
                "found": entry.found,
                "identifiability": entry.identifiability,
                "assumptions": entry.assumptions,
                **(
                    {"acknowledged_assumptions": entry.acknowledged_assumptions}
                    if has_integrity
                    else {}
                ),
                "applied_before": entry.applied_before,
                "evidence": entry.evidence,
                "correction_table": entry.correction_table,
                "notes": entry.notes,
            }
            for entry in plan.entries
        ],
        **integrity,
    }


def write_correction_plan(plan: CorrectionPlan, path: str | Path) -> None:
    """Check and write a correction plan as YAML.

    Parameters
    ----------
    plan : CorrectionPlan
        The plan.
    path : str or pathlib.Path
        The file to write; it is replaced in one step, so a reader never sees
        part of it.
    """
    check_correction_plan(plan)
    header = (
        "# CytoDxRx correction plan. Change only status (proposed, approved or\n"
        "# rejected) and, for under_assumption entries, acknowledged_assumptions\n"
        "# (true or false). apply uses only the approved entries.\n"
    )
    if plan.run_id is not None:
        header += f"# Approve from the report of the same run: {plan.run_id}.\n"
    write_atomically(
        path,
        header
        + yaml.safe_dump(correction_plan_to_dict(plan), sort_keys=False, width=88),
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
        If the plan repeats a key or breaks a rule; see `check_correction_plan`.
    """
    return read_correction_plan_snapshot(path)[0]


def read_correction_plan_snapshot(path: str | Path) -> tuple[CorrectionPlan, str]:
    """Read and check a correction plan, and return the checksum of what was read.

    The file is read once: the plan and the checksum come from the same bytes,
    so a file edited while it is being used cannot be recorded with a checksum
    of something that was not applied.

    Parameters
    ----------
    path : str or pathlib.Path
        The YAML file.

    Returns
    -------
    tuple of CorrectionPlan and str
        The plan and the SHA-256 checksum of the bytes it was read from.

    Raises
    ------
    CorrectionPlanError
        If the plan repeats a key or breaks a rule; see `check_correction_plan`.
    """
    path = Path(path)
    data = path.read_bytes()
    text = data.decode("utf-8")
    plan = correction_plan_from_dict(
        load_yaml(text, f"correction plan {path.name}", CorrectionPlanError)
    )
    return plan, hashlib.sha256(data).hexdigest()
