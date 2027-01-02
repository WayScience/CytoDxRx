"""Table interoperability helpers between Polars and pandas DataFrames.

CytoDxRx uses Polars internally for fast table I/O and streaming Parquet
operations while continuing to accept and return pandas DataFrames at public
entrypoints for compatibility with the pycytominer ecosystem.
"""

from typing import TypeAlias, TypeVar

import pandas as pd
import polars as pl

TableFrame: TypeAlias = pl.DataFrame | pd.DataFrame
FrameT = TypeVar("FrameT", pl.DataFrame, pd.DataFrame)


def as_polars(frame: TableFrame) -> pl.DataFrame:
    """Return ``frame`` as a Polars DataFrame.

    Parameters
    ----------
    frame : polars.DataFrame or pandas.DataFrame
        Input table.

    Returns
    -------
    polars.DataFrame
        ``frame`` unchanged if already Polars, otherwise converted from pandas.
    """
    if isinstance(frame, pl.DataFrame):
        return frame
    return pl.from_pandas(frame)


def as_pandas(frame: TableFrame) -> pd.DataFrame:
    """Return ``frame`` as a pandas DataFrame.

    Parameters
    ----------
    frame : polars.DataFrame or pandas.DataFrame
        Input table.

    Returns
    -------
    pandas.DataFrame
        ``frame`` unchanged if already pandas, otherwise converted from Polars.
    """
    if isinstance(frame, pd.DataFrame):
        return frame
    return frame.to_pandas()


def match_frame_type(result: pl.DataFrame, template: FrameT) -> FrameT:
    """Convert ``result`` to match the DataFrame library of ``template``.

    Parameters
    ----------
    result : polars.DataFrame
        Computed result table.
    template : polars.DataFrame or pandas.DataFrame
        Caller-provided table whose type determines the return type.

    Returns
    -------
    polars.DataFrame or pandas.DataFrame
        ``result`` as Polars if ``template`` is Polars, else as pandas (with
        the index of ``template`` preserved when row counts match).
    """
    if isinstance(template, pl.DataFrame):
        return result
    converted = result.to_pandas()
    if len(converted) == len(template):
        converted.index = template.index
    return converted
