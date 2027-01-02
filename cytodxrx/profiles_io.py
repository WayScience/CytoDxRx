"""Reading well-level profiles from parquet or CSV files using Polars."""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow.parquet as pq

from cytodxrx.design import PLATE
from cytodxrx.exceptions import ExperimentError
from cytodxrx.tables import strip_blank_csv_lines

# Default missing-value tokens recognized by pandas.read_csv.
_PANDAS_NULL_VALUES = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
]


def _is_csv(path: Path) -> bool:
    """Return whether ``path`` ends in ``.csv`` or ``.csv.gz`` (case-insensitive)."""
    suffixes = [suffix.lower() for suffix in path.suffixes]
    return suffixes[-1:] == [".csv"] or suffixes[-2:] == [".csv", ".gz"]


def _stored_pandas_index_columns(path: Path) -> list[str]:
    """Return field names stored as pandas index columns in a Parquet file."""
    metadata = pq.read_schema(path).metadata
    if not metadata or b"pandas" not in metadata:
        return []
    pandas_meta = json.loads(metadata[b"pandas"].decode("utf-8"))
    return [
        entry
        for entry in pandas_meta.get("index_columns", [])
        if isinstance(entry, str)
    ]


def _normalize_empty_feature_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Cast all-empty non-metadata columns to Float64 so concatenation stays numeric."""
    casts = [
        pl.col(name).cast(pl.Float64)
        for name, dtype in frame.schema.items()
        if not name.startswith("Metadata_")
        and (
            dtype == pl.Null
            or (
                dtype == pl.String
                and frame.height > 0
                and frame[name].null_count() == frame.height
            )
        )
    ]
    return frame.with_columns(casts) if casts else frame


def read_profiles(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Read and stack profile files via Polars.

    Parameters
    ----------
    paths : sequence of str or pathlib.Path
        Parquet (``.parquet``) or CSV (``.csv``, ``.csv.gz``) files, in the
        order to stack them.

    Returns
    -------
    pandas.DataFrame
        The rows of every file, with non-missing ``Metadata_Plate`` values read
        as text.

    Raises
    ------
    ValueError
        If no file is given or a file has another extension.
    cytodxrx.exceptions.ExperimentError
        If the profiles have no ``Metadata_Plate`` column.
    """
    if not paths:
        msg = "no profile files: set profiles in the experiment file"
        raise ValueError(msg)
    tables: list[pl.DataFrame] = []
    for path in map(Path, paths):
        if path.suffix.lower() == ".parquet":
            frame = pl.read_parquet(path)
            index_cols = [
                col
                for col in _stored_pandas_index_columns(path)
                if col in frame.columns
            ]
            if index_cols:
                frame = frame.drop(index_cols)
        elif _is_csv(path):
            frame = pl.read_csv(
                strip_blank_csv_lines(path),
                schema_overrides={PLATE: pl.String},
                null_values=_PANDAS_NULL_VALUES,
                infer_schema_length=None,
            )
        else:
            msg = f"{path.name}: profiles must be .parquet or .csv files"
            raise ValueError(msg)
        if PLATE not in frame.columns:
            msg = f"the profiles have no column [{PLATE!r}]"
            raise ExperimentError(msg)
        frame = _normalize_empty_feature_columns(
            frame.with_columns(pl.col(PLATE).cast(pl.String))
        )
        tables.append(frame)
    combined = (
        tables[0] if len(tables) == 1 else pl.concat(tables, how="diagonal_relaxed")
    )
    return combined.to_pandas()
