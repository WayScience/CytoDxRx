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
import polars as pl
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
from cytodxrx.tables import FrameT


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
    plan_path: str | Path, profiles: FrameT
) -> tuple[FrameT, dict]:
    """Add the approved corrections of a plan to profiles.

    Parameters
    ----------
    plan_path : str or pathlib.Path
        The correction plan file.
    profiles : polars.DataFrame or pandas.DataFrame
        Well-level or single-cell profiles with ``Metadata_Plate`` and
        ``Metadata_Well``, in the original units the plan was fitted in.

    Returns
    -------
    tuple of (polars.DataFrame or pandas.DataFrame) and dict
        The corrected profiles (same frame type as ``profiles``, other columns
        unchanged) and the provenance.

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
        if isinstance(profiles, pl.DataFrame):
            return profiles.clone(), provenance
        return profiles.copy(), provenance
    if isinstance(profiles, pl.DataFrame):
        return _apply_polars_frame(
            profiles, combined, PlateFormat(rows, columns)
        ), provenance
    canonical = PlateFormat(rows, columns).normalize_all(profiles[WELL])
    return add_correction_table(profiles, combined, canonical), provenance


def _build_shift_lookup(
    keys_df: pl.DataFrame,
    combined: pd.DataFrame,
    plate_format: PlateFormat,
    batch_features: list[str],
) -> pl.DataFrame:
    """Validate unique (plate, raw_well) keys and build a Polars shift lookup table."""
    plates_raw = keys_df["__plate"].to_list()
    wells_raw = keys_df["__well_raw"].to_list()
    canonical = plate_format.normalize_all(pd.Series(wells_raw, dtype=object))

    indexed = combined.set_index(list(KEY_COLUMNS))
    keys_index = pd.MultiIndex.from_arrays([plates_raw, canonical])
    position = indexed.index.get_indexer(keys_index)
    if (position < 0).any():
        uncovered = keys_index[position < 0].unique()[:5].tolist()
        msg = f"the correction table does not cover these plates and wells: {uncovered}"
        raise ExperimentError(msg)

    shift_values = indexed[batch_features].to_numpy(dtype=np.float64)[position]
    data: dict[str, object] = {
        "__plate": keys_df["__plate"],
        "__well_raw": keys_df["__well_raw"],
    }
    for j, feature in enumerate(batch_features):
        data[f"__shift_{feature}"] = shift_values[:, j]
    return pl.DataFrame(data)


def _apply_polars_frame(
    profiles: pl.DataFrame,
    combined: pd.DataFrame,
    plate_format: PlateFormat,
) -> pl.DataFrame:
    """Add ``combined`` shifts to an in-memory Polars DataFrame."""
    plate_col = KEY_COLUMNS[0]
    schema_names = set(profiles.columns)
    batch_features = [f for f in feature_columns(combined) if f in schema_names]
    if not batch_features:
        # Still validate plate/well coverage even when no feature columns overlap
        keys_df = profiles.select(
            [
                pl.col(plate_col).cast(pl.String).alias("__plate"),
                pl.col(WELL).alias("__well_raw"),
            ]
        ).unique()
        _build_shift_lookup(keys_df, combined, plate_format, [])
        return profiles.clone()

    keys_df = profiles.select(
        [
            pl.col(plate_col).cast(pl.String).alias("__plate"),
            pl.col(WELL).alias("__well_raw"),
        ]
    ).unique()
    lookup = _build_shift_lookup(keys_df, combined, plate_format, batch_features)
    orig_cols = list(profiles.columns)
    joined = (
        profiles.with_columns(
            [
                pl.col(plate_col).cast(pl.String).alias("__plate"),
                pl.col(WELL).alias("__well_raw"),
            ]
        )
        .join(lookup, on=["__plate", "__well_raw"], how="left", maintain_order="left")
        .with_columns(
            [
                (pl.col(f).cast(pl.Float64) + pl.col(f"__shift_{f}")).alias(f)
                for f in batch_features
            ]
        )
        .select(orig_cols)
    )
    return joined


def apply_correction_plan_to_parquet(
    plan_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    batch_size: int = 100_000,
) -> dict:
    """Apply a plan to a parquet file using Polars streaming.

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
        the write finishes.
    batch_size : int, optional
        Target Parquet row group size for the output file.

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

    num_rows = pq.ParquetFile(input_path).metadata.num_rows
    lf = pl.scan_parquet(input_path)
    orig_cols = list(lf.collect_schema().names())
    plate_col = KEY_COLUMNS[0]

    partial = staging_path(output_path)
    try:
        if combined is None:
            lf.sink_parquet(partial, row_group_size=batch_size)
        else:
            schema_names = set(orig_cols)
            batch_features = [
                feature
                for feature in feature_columns(combined)
                if feature in schema_names
            ]
            # Validate all unique (plate, raw_well) keys up front using only 2 columns
            keys_df = (
                lf.select(
                    [
                        pl.col(plate_col).cast(pl.String).alias("__plate"),
                        pl.col(WELL).alias("__well_raw"),
                    ]
                )
                .unique()
                .collect()
            )
            lookup = _build_shift_lookup(
                keys_df, combined, plate_format, batch_features
            )
            if not batch_features:
                lf.sink_parquet(partial, row_group_size=batch_size)
            else:
                (
                    lf.with_columns(
                        [
                            pl.col(plate_col).cast(pl.String).alias("__plate"),
                            pl.col(WELL).alias("__well_raw"),
                        ]
                    )
                    .join(
                        lookup.lazy(),
                        on=["__plate", "__well_raw"],
                        how="left",
                        maintain_order="left",
                    )
                    .with_columns(
                        [
                            (pl.col(f).cast(pl.Float64) + pl.col(f"__shift_{f}")).alias(
                                f
                            )
                            for f in batch_features
                        ]
                    )
                    .select(orig_cols)
                    .sink_parquet(partial, row_group_size=batch_size)
                )
        move_into_place(partial, output_path)
    finally:
        partial.unlink(missing_ok=True)
    provenance["rows"] = int(num_rows)
    return provenance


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
