"""The apply step: add the approved corrections to profiles.

`apply_correction_plan` reads a correction plan, checks it and the checksums of
its tables, and adds the approved correction tables, by plate and well, to
well-level or single-cell profiles.
`apply_correction_plan_to_parquet` does the same for a parquet file too large to
read at once, one batch of rows at a time.
Both return a provenance record: the plan, its checksum, its run, and the
entries and tables that were applied. The plan is read once, so what is applied
and the checksum recorded come from the same bytes.
`publish_with_provenance` moves a staged output and its provenance into place
so that a provenance file never describes data it was not written with.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cytodxrx import __version__
from cytodxrx.atomic_files import (
    final_mode,
    move_into_place,
    staging_path,
    write_atomically,
)
from cytodxrx.correction_table import (
    KEY_COLUMNS,
    add_correction_table,
    feature_columns,
    read_correction_table,
)
from cytodxrx.design import WELL
from cytodxrx.exceptions import ExperimentError
from cytodxrx.plan.correction_plan import (
    CorrectionPlan,
    read_correction_plan_snapshot,
)
from cytodxrx.plate import PlateFormat


def _combined_table(plan: CorrectionPlan, plan_dir: Path) -> pd.DataFrame | None:
    """Sum the approved correction tables into one; None if none is approved."""
    # every correction is a constant per well, so the approved tables can be
    # summed and added once
    combined: pd.DataFrame | None = None
    for entry in plan.approved():
        assert entry.correction_table is not None
        raw_path = Path(entry.correction_table["path"])
        if raw_path.is_absolute() or ".." in raw_path.parts:
            msg = (
                f"correction table path {entry.correction_table['path']!r} "
                f"points outside {plan_dir}"
            )
            raise ExperimentError(msg)
        table = read_correction_table(
            plan_dir / raw_path,
            entry.correction_table["sha256"],
            run_id=plan.run_id,
            technical_artifact=entry.technical_artifact,
        )
        table = table.set_index(list(KEY_COLUMNS))[feature_columns(table)]
        table = table.astype(np.float64)
        combined = table if combined is None else combined.add(table, fill_value=0.0)
    if combined is None:
        return None
    if combined.isna().to_numpy().any():
        msg = "the approved correction tables do not cover the same wells"
        raise ExperimentError(msg)
    return combined.reset_index()


def _provenance(plan: CorrectionPlan, plan_path: Path, plan_sha256: str) -> dict:
    """Return the provenance record: the plan, its checksum, and the applied tables."""
    return {
        "applied_by": f"cytodxrx {__version__}",
        "correction_plan": str(plan_path),
        "correction_plan_sha256": plan_sha256,
        "run_id": plan.run_id,
        "written_by": plan.software_version,
        "applied": [
            {
                "technical_artifact": entry.technical_artifact,
                "correction_table": entry.correction_table["path"],
                "sha256": entry.correction_table["sha256"],
            }
            for entry in plan.approved()
            if entry.correction_table is not None
        ],
    }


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
    cytodxrx.plan.correction_plan.CorrectionPlanError
        If the plan breaks a rule.
    cytodxrx.exceptions.ExperimentError
        If a table changed since the plan was written, or a row's plate and well
        is not covered by the corrections.
    """
    plan_path = Path(plan_path).resolve()
    plan, plan_sha256 = read_correction_plan_snapshot(plan_path)
    rows, columns = plan.experiment["plate_format"]
    combined = _combined_table(plan, plan_path.parent)
    provenance = _provenance(plan, plan_path, plan_sha256)
    if combined is None:
        return profiles.copy(), provenance
    canonical = PlateFormat(rows, columns).normalize_all(profiles[WELL])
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
        The corrected parquet file to write, with the same columns. It must not
        be the input file. Integer feature columns that are corrected become
        float64, so that a fractional shift is kept. The file is written to a
        temporary file of its own next to its final path (created exclusively, so
        it can be neither the input nor another run's), and moved there only when
        every batch is written.
    batch_size : int, optional
        The number of rows read at a time.

    Returns
    -------
    dict
        The provenance, with the number of rows written.

    Raises
    ------
    ValueError
        If the output is the input file.
    """
    input_path, output_path = Path(input_path), Path(output_path)
    check_output_is_not_input(input_path, output_path)
    plan_path = Path(plan_path).resolve()
    plan, plan_sha256 = read_correction_plan_snapshot(plan_path)
    rows, columns = plan.experiment["plate_format"]
    plate_format = PlateFormat(rows, columns)
    combined = _combined_table(plan, plan_path.parent)
    provenance = _provenance(plan, plan_path, plan_sha256)
    source = pq.ParquetFile(input_path)
    schema = _corrected_schema(source.schema_arrow, combined)
    indexed: pd.DataFrame | None = None
    batch_features: list[str] = []
    shift_values: np.ndarray | None = None
    if combined is not None:
        indexed = combined.set_index(list(KEY_COLUMNS))
        schema_names = set(schema.names)
        batch_features = [
            feature for feature in feature_columns(indexed) if feature in schema_names
        ]
        shift_values = indexed[batch_features].to_numpy(dtype=np.float64)
    written = 0
    partial = staging_path(output_path)
    try:
        with pq.ParquetWriter(partial, schema) as writer:
            for batch in source.iter_batches(batch_size=batch_size):
                frame = batch.to_pandas()
                if indexed is not None and shift_values is not None:
                    canonical = plate_format.normalize_all(frame[WELL])
                    keys = pd.MultiIndex.from_arrays(
                        [frame[KEY_COLUMNS[0]].astype(str).to_numpy(), canonical]
                    )
                    position = indexed.index.get_indexer(keys)
                    if (position < 0).any():
                        uncovered = keys[position < 0].unique()[:5].tolist()
                        msg = (
                            "the correction table does not cover these plates "
                            f"and wells: {uncovered}"
                        )
                        raise ExperimentError(msg)
                    frame[batch_features] = (
                        frame[batch_features].to_numpy(dtype=np.float64)
                        + shift_values[position]
                    )
                writer.write_table(
                    pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
                )
                written += len(frame)
        move_into_place(partial, output_path)
    finally:
        partial.unlink(missing_ok=True)
    provenance["rows"] = written
    return provenance


def _corrected_schema(schema: pa.Schema, combined: pd.DataFrame | None) -> pa.Schema:
    """Return the input schema with corrected integer feature columns as float64."""
    if combined is None:
        return schema
    corrected = set(feature_columns(combined))
    for index, field in enumerate(schema):
        if field.name in corrected and pa.types.is_integer(field.type):
            schema = schema.set(index, field.with_type(pa.float64()))
    return schema


def check_output_is_not_input(input_path: str | Path, output_path: str | Path) -> None:
    """Refuse an output path that is the input file.

    Parameters
    ----------
    input_path : str or pathlib.Path
        The input file.
    output_path : str or pathlib.Path
        The output file to write.

    Raises
    ------
    ValueError
        If both paths name the same file.
    """
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.resolve() == input_path.resolve() or (
        output_path.exists() and output_path.samefile(input_path)
    ):
        msg = f"the output {output_path} is the input file; choose another path"
        raise ValueError(msg)


def provenance_path(output_path: str | Path) -> Path:
    """Return where the provenance of a corrected file goes.

    Parameters
    ----------
    output_path : str or pathlib.Path
        The corrected file.

    Returns
    -------
    pathlib.Path
        ``<name>.provenance.json`` next to it.
    """
    path = Path(output_path)
    return path.with_name(path.name + ".provenance.json")


def write_provenance(provenance: dict, output_path: str | Path) -> Path:
    """Write the provenance next to a corrected file, in one step.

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
    return write_atomically(
        provenance_path(output_path), json.dumps(provenance, indent=2) + "\n"
    )


def publish_with_provenance(
    staged_output: str | Path, provenance: dict, output_path: str | Path
) -> Path:
    """Move a staged corrected file and its provenance into place.

    The provenance is staged first. Then the old provenance file is removed, the
    output is moved into place, and the provenance is moved next to it. If this
    stops part way, the result is the old output and its provenance, or an
    output without provenance, never an output beside the provenance of another.
    This holds while one process at a time publishes to ``output_path``.
    An output that is replaced keeps its permissions.

    Parameters
    ----------
    staged_output : str or pathlib.Path
        The corrected file, written in full, in the folder of ``output_path``.
    provenance : dict
        The provenance of the corrected file.
    output_path : str or pathlib.Path
        Where the corrected file goes.

    Returns
    -------
    pathlib.Path
        The provenance file.
    """
    output_path = Path(output_path)
    target = provenance_path(output_path)
    staged_provenance = staging_path(target)
    try:
        staged_provenance.write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        # both files are written before they get their final permissions, so a
        # read-only output or provenance file can still be replaced
        staged_provenance.chmod(final_mode(target))
        Path(staged_output).chmod(final_mode(output_path))
        target.unlink(missing_ok=True)
        os.replace(staged_output, output_path)
        os.replace(staged_provenance, target)
    finally:
        staged_provenance.unlink(missing_ok=True)
    return target
