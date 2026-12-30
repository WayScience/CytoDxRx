"""Correction tables: the shift of every well and feature, keyed on plate and well.

A correction table has the columns ``Metadata_Plate`` and ``Metadata_Well`` and
one float32 column per corrected feature.
Adding a table to profiles, by plate and well, applies the correction.
A feature that is not a column of the table is not changed.
Tables are written as parquet files.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from cytodxrx.design import PLATE, WELL
from cytodxrx.exceptions import ExperimentError

KEY_COLUMNS = (PLATE, WELL)
TABLE_DTYPE = np.float32
"""Shifts are stored as float32, as in the pccma pipeline, to keep tables small."""


def build_correction_table(
    plates: np.ndarray,
    wells: np.ndarray,
    shift: np.ndarray,
    features: list[str],
    corrected_features: np.ndarray,
) -> pd.DataFrame:
    """Build a correction table from a shift.

    Parameters
    ----------
    plates, wells : numpy.ndarray
        The plate and the canonical well name of every row of ``shift``.
    shift : numpy.ndarray
        Wells by features, the constant to add, in original units.
    features : list of str
        The names of the columns of ``shift``.
    corrected_features : numpy.ndarray
        Whether each feature is corrected; only those become columns.

    Returns
    -------
    pandas.DataFrame
        The correction table, one row per well, sorted by plate and well.
    """
    kept = [
        feature
        for feature, keep in zip(features, corrected_features, strict=True)
        if keep
    ]
    table = pd.DataFrame(
        shift[:, np.asarray(corrected_features, dtype=bool)].astype(TABLE_DTYPE),
        columns=kept,
    )
    table.insert(0, WELL, np.asarray(wells, dtype=str))
    table.insert(0, PLATE, np.asarray(plates, dtype=str))
    return table.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(drop=True)


def check_correction_table(table: pd.DataFrame) -> None:
    """Check that a table is a correction table.

    Parameters
    ----------
    table : pandas.DataFrame
        The table to check.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If a key column is missing, a plate and well appear twice, or a value is
        not finite.
    """
    missing = [column for column in KEY_COLUMNS if column not in table.columns]
    if missing:
        needed = list(KEY_COLUMNS)
        msg = f"a correction table needs the columns {needed}; missing {missing}"
        raise ExperimentError(msg)
    if table.duplicated(list(KEY_COLUMNS)).any():
        msg = "a correction table lists a plate and well more than once"
        raise ExperimentError(msg)
    values = table.drop(columns=list(KEY_COLUMNS)).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        msg = "a correction table has a value that is not finite"
        raise ExperimentError(msg)


def file_checksum(path: str | Path) -> str:
    """Return the SHA-256 checksum of a file.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.

    Returns
    -------
    str
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_correction_table(table: pd.DataFrame, path: str | Path) -> str:
    """Write a correction table and return the checksum of the file.

    Parameters
    ----------
    table : pandas.DataFrame
        The correction table.
    path : str or pathlib.Path
        The parquet file to write.

    Returns
    -------
    str
        The SHA-256 checksum of the written file, so a correction plan can tell
        whether the file was changed.
    """
    check_correction_table(table)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return file_checksum(path)


def read_correction_table(
    path: str | Path, checksum: str | None = None
) -> pd.DataFrame:
    """Read and check a correction table.

    Parameters
    ----------
    path : str or pathlib.Path
        The parquet file.
    checksum : str, optional
        The expected SHA-256 checksum; a different file is an error. The file
        is read once, and the bytes that were checked are the bytes decoded.

    Returns
    -------
    pandas.DataFrame
        The correction table.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If the checksum differs or the table is not a correction table.
    """
    # hash and decode the same bytes, so a file replaced after the check cannot
    # be used under the checksum the plan approved
    data = Path(path).read_bytes()
    if checksum is not None and hashlib.sha256(data).hexdigest() != checksum:
        msg = f"{path} has changed since the correction plan was written"
        raise ExperimentError(msg)
    table = pd.read_parquet(io.BytesIO(data))
    check_correction_table(table)
    return table


def add_correction_table(
    profiles: pd.DataFrame,
    table: pd.DataFrame,
    canonical_wells: np.ndarray | None = None,
) -> pd.DataFrame:
    """Add a correction table to well-level or single-cell profiles.

    Parameters
    ----------
    profiles : pandas.DataFrame
        Profiles with ``Metadata_Plate`` and ``Metadata_Well``; several rows may
        share a plate and well (single cells).
    table : pandas.DataFrame
        The correction table.
    canonical_wells : numpy.ndarray, optional
        The canonical well name of every row of ``profiles``; by default the
        well column as it is.

    Returns
    -------
    pandas.DataFrame
        A copy of ``profiles`` with the shift added to every feature of the
        table that is a column of ``profiles``; other columns are unchanged.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If a row of ``profiles`` has a plate and well that the table does not
        cover.
    """
    wells = (
        profiles[WELL].astype(str).to_numpy()
        if canonical_wells is None
        else canonical_wells
    )
    keys = pd.MultiIndex.from_arrays([profiles[PLATE].astype(str).to_numpy(), wells])
    indexed = table.set_index(list(KEY_COLUMNS))
    position = indexed.index.get_indexer(keys)
    if (position < 0).any():
        uncovered = keys[position < 0].unique()[:5].tolist()
        msg = f"the correction table does not cover these plates and wells: {uncovered}"
        raise ExperimentError(msg)
    features = [feature for feature in indexed.columns if feature in profiles.columns]
    corrected = profiles.copy()
    shift = indexed[features].to_numpy(dtype=np.float64)[position]
    corrected[features] = profiles[features].to_numpy(dtype=np.float64) + shift
    return corrected
