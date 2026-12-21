"""Tests for correction tables."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import cytodxrx
from cytodxrx.correction_table import (
    FORMAT_VERSION,
    RUN_ID,
    TECHNICAL_ARTIFACT,
    add_correction_table,
    build_correction_table,
    read_correction_table,
    stack_correction_tables,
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
        run_id="run-1",
        technical_artifact="tilt",
    )


def test_only_corrected_features_become_columns_and_rows_are_sorted() -> None:
    table = _table()
    assert list(table.columns) == [
        "Metadata_Plate",
        "Metadata_Well",
        "Metadata_cytodxrx_run_id",
        "Metadata_cytodxrx_technical_artifact",
        "f1",
        "f3",
    ]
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
    write_correction_table(_table().assign(f1=0.0), path)
    with pytest.raises(ExperimentError, match="has changed"):
        read_correction_table(path, checksum)


def test_a_table_replaced_after_its_check_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another process replaces the file just after its checksum is taken; the
    # table returned must be the one that matched the checksum, not the new file.
    path = tmp_path / "tilt.parquet"
    checksum = write_correction_table(_table(), path)
    write_correction_table(_table().assign(f1=0.0), tmp_path / "other.parquet")
    other = (tmp_path / "other.parquet").read_bytes()
    real_sha256 = hashlib.sha256

    class ReplaceAfterHashing:
        def __init__(self, *args: object) -> None:
            self.digest = real_sha256(*args)

        def update(self, data: bytes) -> None:
            self.digest.update(data)

        def hexdigest(self) -> str:
            path.write_bytes(other)
            return self.digest.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", ReplaceAfterHashing)
    table = read_correction_table(path, checksum)
    monkeypatch.undo()
    pd.testing.assert_frame_equal(table, _table())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda table: pd.concat([table, table.head(1)]), "more than once"),
        (lambda table: table.drop(columns=RUN_ID), "missing"),
        (lambda table: table.assign(Metadata_Other=1), "unknown metadata"),
        (
            lambda table: table.assign(**{TECHNICAL_ARTIFACT: ["tilt", "cell_count"]}),
            "one value",
        ),
        (lambda table: table.assign(f1=np.inf), "not finite"),
    ],
)
def test_a_table_that_breaks_the_format_is_not_written(
    tmp_path: Path, change: Callable, message: str
) -> None:
    with pytest.raises(ExperimentError, match=message):
        write_correction_table(change(_table()), tmp_path / "x.parquet")


def test_a_file_records_its_format_and_labels(tmp_path: Path) -> None:
    path = tmp_path / "tilt.parquet"
    write_correction_table(_table(), path)
    record = json.loads(pq.read_schema(path).metadata[b"cytodxrx_correction_table"])
    assert record == {
        "format_version": FORMAT_VERSION,
        "software_version": cytodxrx.__version__,
        "run_id": "run-1",
        "technical_artifact": "tilt",
        "units": "original",
        "operation": "add",
    }


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (None, "not a CytoDxRx correction table"),
        (
            {"format_version": 99, "run_id": "run-1", "technical_artifact": "tilt"},
            "format version 99",
        ),
        (
            {
                "format_version": FORMAT_VERSION,
                "run_id": "run-2",
                "technical_artifact": "tilt",
            },
            "differs between its metadata and its rows",
        ),
    ],
)
def test_a_file_without_a_known_record_is_not_read(
    tmp_path: Path, record: dict | None, message: str
) -> None:
    path = tmp_path / "tilt.parquet"
    arrow = pa.Table.from_pandas(_table(), preserve_index=False)
    if record is not None:
        arrow = arrow.replace_schema_metadata(
            {b"cytodxrx_correction_table": json.dumps(record).encode()}
        )
    pq.write_table(arrow, path)
    with pytest.raises(ExperimentError, match=message):
        read_correction_table(path)


@pytest.mark.parametrize(
    ("expected", "message"),
    [
        ({"run_id": "run-2"}, "run-2"),
        ({"technical_artifact": "cell_count"}, "cell_count"),
    ],
)
def test_a_table_of_another_run_or_artifact_is_not_read(
    tmp_path: Path, expected: dict, message: str
) -> None:
    path = tmp_path / "tilt.parquet"
    write_correction_table(_table(), path)
    read_correction_table(path, run_id="run-1", technical_artifact="tilt")
    with pytest.raises(ExperimentError, match=message):
        read_correction_table(path, **expected)


def test_stacked_tables_give_each_artifact_its_shift() -> None:
    # The tilt table corrects f1 and f3; the cell count table corrects f2 only.
    # Stacked, every row has all three features, 0 where its table does not
    # shift one.
    cell_count = build_correction_table(
        np.array(["P1", "P2"]),
        np.array(["A01", "A01"]),
        np.array([[3.0], [4.0]]),
        ["f2"],
        np.array([True]),
        run_id="run-1",
        technical_artifact="cell_count",
    )
    stacked = stack_correction_tables([_table(), cell_count])
    assert list(stacked.columns[4:]) == ["f1", "f3", "f2"]
    by_artifact = stacked.set_index(
        ["Metadata_cytodxrx_technical_artifact", "Metadata_Plate"]
    )
    assert by_artifact.loc[("tilt", "P1"), ["f1", "f2"]].tolist() == [2.0, 0.0]
    assert by_artifact.loc[("cell_count", "P2"), ["f1", "f2"]].tolist() == [0.0, 4.0]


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
        run_id="run-1",
        technical_artifact="tilt",
    )
    cells = pd.DataFrame(
        {"Metadata_Plate": "P1", "Metadata_Well": "A01", "f": cell_values}
    )
    corrected = add_correction_table(cells, table)
    expected = np.median(cell_values) + np.float32(shift)
    assert np.median(corrected["f"]) == pytest.approx(expected, rel=1e-9, abs=1e-9)
