"""The apply step: add the approved corrections to profiles.

`apply_correction_plan` reads a correction plan, checks it and the checksums of
its tables, and adds the approved correction tables, by plate and well, to
well-level or single-cell profiles.
`apply_correction_plan_to_parquet` does the same for a parquet file too large to
read at once, one batch of rows at a time.
Both return a provenance record: the plan, its checksum, and the entries and
tables that were applied.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cytodxrx import __version__
from cytodxrx.correction_plan import CorrectionPlan, read_correction_plan
from cytodxrx.correction_table import (
    KEY_COLUMNS,
    add_correction_table,
    file_checksum,
    read_correction_table,
)
from cytodxrx.design import WELL
from cytodxrx.exceptions import ExperimentError
from cytodxrx.plate import PlateFormat


def _combined_table(plan: CorrectionPlan, plan_dir: Path) -> pd.DataFrame | None:
    """Sum the approved correction tables into one; None if none is approved."""
    # every correction is a constant per well, so the approved tables can be
    # summed and added once
    combined: pd.DataFrame | None = None
    for entry in plan.approved():
        table = read_correction_table(
            plan_dir / entry.correction_table["path"], entry.correction_table["sha256"]
        ).set_index(list(KEY_COLUMNS))
        table = table.astype(np.float64)
        combined = table if combined is None else combined.add(table, fill_value=0.0)
    if combined is None:
        return None
    if combined.isna().to_numpy().any():
        msg = "the approved correction tables do not cover the same wells"
        raise ExperimentError(msg)
    return combined.reset_index()


def _provenance(plan: CorrectionPlan, plan_path: Path) -> dict:
    """Return the provenance record: the plan, its checksum, and the applied tables."""
    return {
        "applied_by": f"cytodxrx {__version__}",
        "correction_plan": str(plan_path),
        "correction_plan_sha256": file_checksum(plan_path),
        "written_by": plan.software_version,
        "applied": [
            {
                "technical_artifact": entry.technical_artifact,
                "correction_table": entry.correction_table["path"],
                "sha256": entry.correction_table["sha256"],
            }
            for entry in plan.approved()
        ],
    }


def _canonical_wells(profiles: pd.DataFrame, plate_format: PlateFormat) -> np.ndarray:
    """Return the canonical name (such as ``A01``) of every row's well."""
    names = profiles[WELL].astype(str)
    unique = {name: plate_format.normalize(name) for name in names.unique()}
    return names.map(unique).to_numpy()


def apply_correction_plan(
    plan_path: str | Path, profiles: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Add the approved corrections of a plan to profiles.

    Parameters
    ----------
    plan_path : str or pathlib.Path
        The correction plan file.
    profiles : pandas.DataFrame
        Well-level or single-cell profiles with ``Metadata_Plate`` and
        ``Metadata_Well``, in the original units the plan was fitted in.

    Returns
    -------
    tuple of pandas.DataFrame and dict
        The corrected profiles (other columns unchanged) and the provenance.

    Raises
    ------
    cytodxrx.correction_plan.CorrectionPlanError
        If the plan breaks a rule.
    cytodxrx.exceptions.ExperimentError
        If a table changed since the plan was written, or a row's plate and well
        is not covered by the corrections.
    """
    plan_path = Path(plan_path).resolve()
    plan = read_correction_plan(plan_path)
    rows, columns = plan.experiment["plate_format"]
    combined = _combined_table(plan, plan_path.parent)
    provenance = _provenance(plan, plan_path)
    if combined is None:
        return profiles.copy(), provenance
    canonical = _canonical_wells(profiles, PlateFormat(rows, columns))
    return add_correction_table(profiles, combined, canonical), provenance


def apply_correction_plan_to_parquet(
    plan_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    batch_size: int = 100_000,
) -> dict:
    """Apply a plan to a parquet file one batch of rows at a time.

    Parameters
    ----------
    plan_path : str or pathlib.Path
        The correction plan file.
    input_path : str or pathlib.Path
        A parquet file of profiles, such as single cells.
    output_path : str or pathlib.Path
        The corrected parquet file to write, with the same columns.
    batch_size : int, optional
        The number of rows read at a time.

    Returns
    -------
    dict
        The provenance, with the number of rows written.
    """
    plan_path = Path(plan_path).resolve()
    plan = read_correction_plan(plan_path)
    rows, columns = plan.experiment["plate_format"]
    plate_format = PlateFormat(rows, columns)
    combined = _combined_table(plan, plan_path.parent)
    provenance = _provenance(plan, plan_path)
    source = pq.ParquetFile(input_path)
    schema = source.schema_arrow
    written = 0
    with pq.ParquetWriter(output_path, schema) as writer:
        for batch in source.iter_batches(batch_size=batch_size):
            frame = batch.to_pandas()
            if combined is not None:
                canonical = _canonical_wells(frame, plate_format)
                corrected = add_correction_table(frame, combined, canonical)
                for name in corrected.columns:
                    if name in combined.columns and name not in KEY_COLUMNS:
                        corrected[name] = corrected[name].astype(frame[name].dtype)
                frame = corrected
            writer.write_table(
                pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
            )
            written += len(frame)
    provenance["rows"] = written
    return provenance


def write_provenance(provenance: dict, output_path: str | Path) -> Path:
    """Write the provenance next to a corrected file.

    Parameters
    ----------
    provenance : dict
        The provenance from `apply_correction_plan`.
    output_path : str or pathlib.Path
        The corrected file; the provenance goes to ``<name>.provenance.json``.

    Returns
    -------
    pathlib.Path
        The provenance file.
    """
    path = Path(output_path)
    target = path.with_name(path.name + ".provenance.json")
    target.write_text(json.dumps(provenance, indent=2) + "\n")
    return target
