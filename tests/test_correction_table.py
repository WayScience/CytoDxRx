"""Tests for correction tables."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cytodxrx.correction_table import (
    add_correction_table,
    build_correction_table,
    read_correction_table,
    write_correction_table,
)
from cytodxrx.exceptions import ExperimentError


def _table() -> pd.DataFrame:
    return build_correction_table(
        np.array(["P2", "P1"]),
        np.array(["A01", "A01"]),
        np.array([[1.0, 5.0, 0.5], [2.0, 6.0, 0.25]]),
        ["f1", "f2", "f3"],
        np.array([True, False, True]),
    )


def test_only_corrected_features_become_columns_and_rows_are_sorted() -> None:
    table = _table()
    assert list(table.columns) == ["Metadata_Plate", "Metadata_Well", "f1", "f3"]
    assert table["Metadata_Plate"].tolist() == ["P1", "P2"]
    assert table["f1"].tolist() == [2.0, 1.0]


def test_a_table_is_added_to_every_cell_of_its_well() -> None:
    # Two cells of P1 A01 and one of P2 A01: f1 gains 2 and 1, f3 gains 0.25 and 0.5,
    # f2 is not in the table and does not change.
    cells = pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1", "P2"],
            "Metadata_Well": ["A01", "A01", "A01"],
            "f1": [0.0, 1.0, 0.0],
            "f2": [7.0, 7.0, 7.0],
            "f3": [1.0, 1.0, 1.0],
        }
    )
    corrected = add_correction_table(cells, _table())
    assert corrected["f1"].tolist() == [2.0, 3.0, 1.0]
    assert corrected["f2"].tolist() == [7.0, 7.0, 7.0]
    assert corrected["f3"].tolist() == [1.25, 1.25, 1.5]
    assert cells["f1"].tolist() == [0.0, 1.0, 0.0]


def test_a_well_the_table_does_not_cover_is_an_error() -> None:
    cells = pd.DataFrame(
        {"Metadata_Plate": ["P3"], "Metadata_Well": ["A01"], "f1": [0.0]}
    )
    with pytest.raises(ExperimentError, match="does not cover"):
        add_correction_table(cells, _table())


def test_a_table_round_trips_and_a_changed_file_is_caught(tmp_path: Path) -> None:
    path = tmp_path / "tilt.parquet"
    checksum = write_correction_table(_table(), path)
    pd.testing.assert_frame_equal(read_correction_table(path, checksum), _table())
    _table().assign(f1=0.0).to_parquet(path, index=False)
    with pytest.raises(ExperimentError, match="has changed"):
        read_correction_table(path, checksum)


def test_a_table_replaced_after_its_check_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another process replaces the file just after its checksum is taken; the
    # table returned must be the one that matched the checksum, not the new file.
    path = tmp_path / "tilt.parquet"
    checksum = write_correction_table(_table(), path)
    real_sha256 = hashlib.sha256

    class ReplaceAfterHashing:
        def __init__(self, *args: object) -> None:
            self.digest = real_sha256(*args)

        def update(self, data: bytes) -> None:
            self.digest.update(data)

        def hexdigest(self) -> str:
            _table().assign(f1=0.0).to_parquet(path, index=False)
            return self.digest.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", ReplaceAfterHashing)
    table = read_correction_table(path, checksum)
    monkeypatch.undo()
    pd.testing.assert_frame_equal(table, _table())


def test_a_table_with_a_repeated_well_is_rejected(tmp_path: Path) -> None:
    table = pd.concat([_table(), _table().head(1)])
    with pytest.raises(ExperimentError, match="more than once"):
        write_correction_table(table, tmp_path / "x.parquet")


@settings(deadline=None, max_examples=50)
@given(
    st.lists(st.floats(-1e3, 1e3), min_size=1, max_size=9),
    st.floats(-1e3, 1e3),
)
def test_the_median_of_corrected_cells_is_the_corrected_well(
    cell_values: list[float], shift: float
) -> None:
    table = build_correction_table(
        np.array(["P1"]),
        np.array(["A01"]),
        np.array([[shift]]),
        ["f"],
        np.array([True]),
    )
    cells = pd.DataFrame(
        {"Metadata_Plate": "P1", "Metadata_Well": "A01", "f": cell_values}
    )
    corrected = add_correction_table(cells, table)
    expected = np.median(cell_values) + np.float32(shift)
    assert np.median(corrected["f"]) == pytest.approx(expected, rel=1e-9, abs=1e-9)
