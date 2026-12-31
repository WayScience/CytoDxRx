"""Tests for reading profile files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytodxrx.design import PLATE, WELL
from cytodxrx.exceptions import ExperimentError
from cytodxrx.profiles_io import read_profiles


def _sample_profiles(plate: object = "P01") -> pd.DataFrame:
    return pd.DataFrame(
        {
            PLATE: [plate, plate],
            WELL: ["A01", "A02"],
            "Cells_Feature_0": [1.0, 2.0],
        }
    )


@pytest.mark.parametrize("name", ["a.parquet", "a.PARQUET", "a.csv", "a.csv.gz"])
def test_read_profiles_reads_supported_formats(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    frame = _sample_profiles(plate=101)
    if name.lower().endswith(".parquet"):
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)
    loaded = read_profiles([path])
    assert loaded[PLATE].tolist() == ["101", "101"]
    assert loaded[WELL].tolist() == ["A01", "A02"]


def test_read_profiles_stacks_multiple_files(tmp_path: Path) -> None:
    first = tmp_path / "p1.parquet"
    second = tmp_path / "p2.csv"
    _sample_profiles("P01").to_parquet(first, index=False)
    _sample_profiles("P02").to_csv(second, index=False)
    loaded = read_profiles([first, second])
    assert loaded[PLATE].tolist() == ["P01", "P01", "P02", "P02"]


def test_read_profiles_preserves_missing_plate_values(tmp_path: Path) -> None:
    path = tmp_path / "missing_plate.parquet"
    frame = pd.DataFrame(
        {
            PLATE: [np.nan, "P01"],
            WELL: ["A01", "A02"],
            "Cells_Feature_0": [1.0, 2.0],
        }
    )
    frame.to_parquet(path, index=False)
    loaded = read_profiles([path])
    assert pd.isna(loaded.loc[0, PLATE])
    assert loaded.loc[1, PLATE] == "P01"


def test_read_profiles_rejects_empty_paths() -> None:
    with pytest.raises(ValueError, match="no profile files"):
        read_profiles([])


@pytest.mark.parametrize(
    "name", ["profiles.tsv", "profiles.parquet.gz", "profiles.xlsx"]
)
def test_read_profiles_rejects_unsupported_extensions(
    tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    path.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match=r"must be \.parquet or \.csv"):
        read_profiles([path])


def test_read_profiles_rejects_missing_plate_column(tmp_path: Path) -> None:
    path = tmp_path / "no_plate.csv"
    pd.DataFrame({WELL: ["A01"], "Cells_Feature_0": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ExperimentError, match="no column"):
        read_profiles([path])
