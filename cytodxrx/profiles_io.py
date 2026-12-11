"""Reading well-level profiles from parquet or CSV files."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cytodxrx.design import PLATE


def read_profiles(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Read and stack profile files.

    Parameters
    ----------
    paths : sequence of str or pathlib.Path
        Parquet (``.parquet``) or CSV files, in the order to stack them.

    Returns
    -------
    pandas.DataFrame
        The rows of every file, with ``Metadata_Plate`` read as text.

    Raises
    ------
    ValueError
        If no file is given or a file has another extension.
    """
    if not paths:
        msg = "no profile files: set profiles in the experiment file"
        raise ValueError(msg)
    tables = []
    for path in map(Path, paths):
        if path.suffix == ".parquet":
            tables.append(pd.read_parquet(path))
        elif path.suffix in {".csv", ".gz"}:
            tables.append(pd.read_csv(path, dtype={PLATE: str}))
        else:
            msg = f"{path.name}: profiles must be .parquet or .csv files"
            raise ValueError(msg)
    profiles = pd.concat(tables, ignore_index=True)
    profiles[PLATE] = profiles[PLATE].astype(str)
    return profiles
