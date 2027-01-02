"""Reading well-level profiles from parquet or CSV files using Polars."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import polars as pl

from cytodxrx.design import PLATE
from cytodxrx.exceptions import ExperimentError


def _is_csv(path: Path) -> bool:
    """Return whether ``path`` ends in ``.csv`` or ``.csv.gz`` (case-insensitive)."""
    suffixes = [suffix.lower() for suffix in path.suffixes]
    return suffixes[-1:] == [".csv"] or suffixes[-2:] == [".csv", ".gz"]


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
        elif _is_csv(path):
            frame = pl.read_csv(
                path,
                schema_overrides={PLATE: pl.String},
                infer_schema_length=10_000,
            )
        else:
            msg = f"{path.name}: profiles must be .parquet or .csv files"
            raise ValueError(msg)
        if PLATE not in frame.columns:
            msg = f"the profiles have no column [{PLATE!r}]"
            raise ExperimentError(msg)
        frame = frame.with_columns(pl.col(PLATE).cast(pl.String))
        tables.append(frame)
    combined = (
        tables[0] if len(tables) == 1 else pl.concat(tables, how="diagonal_relaxed")
    )
    return combined.to_pandas()
