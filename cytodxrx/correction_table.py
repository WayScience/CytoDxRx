"""Correction tables: the shift of every well and feature, in a standard format.

A correction table is a parquet file with one row per well:

- ``Metadata_Plate`` and ``Metadata_Well``, the keys to join on profiles;
- ``Metadata_cytodxrx_run_id``, the discover run that fitted it;
- ``Metadata_cytodxrx_technical_artifact``, the artifact it corrects;
- one float32 column per corrected feature, named as in the profiles, holding
  the constant to **add** to that feature in its original units.

Every column that is not a ``Metadata_`` column is a feature. A feature that is
not a column of the table is not changed. The file also carries a JSON record
under the key ``cytodxrx_correction_table`` of its parquet metadata: the format
version, the version of CytoDxRx that wrote it, the run, the artifact, the units
and the operation. A reader refuses a format version it does not know.

The run and artifact columns make tables of several artifacts or runs one table
when stacked (`stack_correction_tables`), so a shift can be used as a covariate
instead of being added.
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cytodxrx import __version__
from cytodxrx.design import PLATE, WELL
from cytodxrx.exceptions import ExperimentError

FORMAT_VERSION = 1
"""The version of the table format that is written and read."""
RUN_ID = "Metadata_cytodxrx_run_id"
TECHNICAL_ARTIFACT = "Metadata_cytodxrx_technical_artifact"
KEY_COLUMNS = (PLATE, WELL)
"""The columns that a table is joined on."""
METADATA_COLUMNS = (*KEY_COLUMNS, RUN_ID, TECHNICAL_ARTIFACT)
"""Every metadata column of a table, in order; the other columns are features."""
FILE_METADATA_KEY = b"cytodxrx_correction_table"
TABLE_DTYPE = np.float32
"""Shifts are stored as float32, as in the pccma pipeline, to keep tables small."""


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Return the feature columns of a table: those that are not ``Metadata_``.

    Parameters
    ----------
    table : pandas.DataFrame
        A correction table, or a sum of tables keyed on plate and well.

    Returns
    -------
    list of str
        The feature columns, in order.
    """
    return [column for column in table.columns if not column.startswith("Metadata_")]


def build_correction_table(  # noqa: PLR0913 - two keyword-only labels
    plates: np.ndarray,
    wells: np.ndarray,
    shift: np.ndarray,
    features: list[str],
    corrected_features: np.ndarray,
    *,
    run_id: str,
    technical_artifact: str,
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
    run_id : str
        The discover run that fitted the shift.
    technical_artifact : str
        The artifact that the shift corrects.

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
    labels = {
        PLATE: np.asarray(plates, dtype=str),
        WELL: np.asarray(wells, dtype=str),
        RUN_ID: run_id,
        TECHNICAL_ARTIFACT: technical_artifact,
    }
    for position, (column, value) in enumerate(labels.items()):
        table.insert(position, column, value)
    return table.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(drop=True)


def _single_value(table: pd.DataFrame, column: str) -> str:
    """Return the one value of a label column; an error if it has several."""
    values = table[column].unique()
    if len(values) != 1:
        msg = f"the column {column} of a correction table must hold one value"
        raise ExperimentError(msg)
    return str(values[0])


def check_correction_table(table: pd.DataFrame) -> None:
    """Check that a table is a correction table.

    Parameters
    ----------
    table : pandas.DataFrame
        The table to check.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If a metadata column is missing or unknown, the run or the artifact
        column holds more than one value, a plate and well appear twice, or a
        value is not finite.
    """
    missing = [column for column in METADATA_COLUMNS if column not in table.columns]
    if missing:
        needed = list(METADATA_COLUMNS)
        msg = f"a correction table needs the columns {needed}; missing {missing}"
        raise ExperimentError(msg)
    unknown = [
        column
        for column in table.columns
        if column.startswith("Metadata_") and column not in METADATA_COLUMNS
    ]
    if unknown:
        msg = f"a correction table has unknown metadata columns {unknown}"
        raise ExperimentError(msg)
    for column in (RUN_ID, TECHNICAL_ARTIFACT):
        _single_value(table, column)
    if table.duplicated(list(KEY_COLUMNS)).any():
        msg = "a correction table lists a plate and well more than once"
        raise ExperimentError(msg)
    values = table[feature_columns(table)].to_numpy(dtype=float)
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


def _file_record(table: pd.DataFrame) -> dict:
    """Return the record written in a table's parquet metadata."""
    return {
        "format_version": FORMAT_VERSION,
        "software_version": __version__,
        "run_id": _single_value(table, RUN_ID),
        "technical_artifact": _single_value(table, TECHNICAL_ARTIFACT),
        "units": "original",
        "operation": "add",
    }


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
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    record = json.dumps(_file_record(table)).encode()
    arrow = arrow.replace_schema_metadata(
        {**(arrow.schema.metadata or {}), FILE_METADATA_KEY: record}
    )
    pq.write_table(arrow, path)
    return file_checksum(path)


def _check_file_record(arrow: pa.Table, table: pd.DataFrame, path: Path) -> None:
    """Check a file's record: a known version, and labels that match its columns."""
    raw = (arrow.schema.metadata or {}).get(FILE_METADATA_KEY)
    if raw is None:
        msg = f"{path} is not a CytoDxRx correction table"
        raise ExperimentError(msg)
    record = json.loads(raw)
    if record.get("format_version") != FORMAT_VERSION:
        msg = (
            f"{path} is a correction table of format version "
            f"{record.get('format_version')}; this CytoDxRx reads version "
            f"{FORMAT_VERSION}"
        )
        raise ExperimentError(msg)
    for key, column in (("run_id", RUN_ID), ("technical_artifact", TECHNICAL_ARTIFACT)):
        if record.get(key) != _single_value(table, column):
            msg = f"the {key} of {path} differs between its metadata and its rows"
            raise ExperimentError(msg)


def read_correction_table(
    path: str | Path,
    checksum: str | None = None,
    *,
    run_id: str | None = None,
    technical_artifact: str | None = None,
) -> pd.DataFrame:
    """Read and check a correction table.

    Parameters
    ----------
    path : str or pathlib.Path
        The parquet file.
    checksum : str, optional
        The expected SHA-256 checksum; a different file is an error. The file
        is read once, and the bytes that were checked are the bytes decoded.
    run_id : str, optional
        The run the table must come from.
    technical_artifact : str, optional
        The artifact the table must correct.

    Returns
    -------
    pandas.DataFrame
        The correction table.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If the checksum differs, the file is not a correction table of this
        format version, or it comes from another run or artifact than expected.
    """
    # hash and decode the same bytes, so a file replaced after the check cannot
    # be used under the checksum the plan approved
    path = Path(path)
    data = path.read_bytes()
    if checksum is not None and hashlib.sha256(data).hexdigest() != checksum:
        msg = f"{path} has changed since the correction plan was written"
        raise ExperimentError(msg)
    arrow = pq.read_table(io.BytesIO(data))
    table = arrow.to_pandas()
    check_correction_table(table)
    _check_file_record(arrow, table, path)
    for expected, column in (
        (run_id, RUN_ID),
        (technical_artifact, TECHNICAL_ARTIFACT),
    ):
        found = _single_value(table, column)
        if expected is not None and found != expected:
            msg = f"{path} has {column} {found!r}, not {expected!r}"
            raise ExperimentError(msg)
    return table


def stack_correction_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack correction tables of several artifacts or runs into one table.

    Parameters
    ----------
    tables : list of pandas.DataFrame
        Correction tables, such as those of one plan.

    Returns
    -------
    pandas.DataFrame
        One row per table and well, with the metadata columns first and every
        feature of any table; a feature that a table does not correct is 0 in
        its rows, since that table does not shift it. Grouping on
        ``Metadata_cytodxrx_technical_artifact`` gives each artifact's shift, for
        use as a covariate.
    """
    stacked = pd.concat(tables, ignore_index=True)
    features = feature_columns(stacked)
    stacked[features] = stacked[features].fillna(0.0).astype(TABLE_DTYPE)
    return stacked[[*METADATA_COLUMNS, *features]]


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
        The correction table, or a sum of tables keyed on plate and well.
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
    features = [
        feature for feature in feature_columns(indexed) if feature in profiles.columns
    ]
    corrected = profiles.copy()
    shift = indexed[features].to_numpy(dtype=np.float64)[position]
    corrected[features] = profiles[features].to_numpy(dtype=np.float64) + shift
    return corrected
