"""Equivalence with the pccma neuroblastoma pipeline (CHP-134 and SK-N-AS).

These tests reproduce the correction tables that the pccma pipeline wrote
(`final_bulk_profiles/<screen>/`) from the same per-plate well profiles, so the
expected values come from an independent implementation.
They need the pccma repository with its data, and are skipped without it:

    export CYTODXRX_PCCMA_DIR=/path/to/pccma_repo1_screen_image_profiling
    uv run pytest -m equivalence

The pccma pipeline replaced spaces in plate names by underscores and dropped empty
wells before correcting; the test prepares the inputs the same way.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytodxrx import correction_registry
from cytodxrx.correction_pipeline import run_corrections
from cytodxrx.corrections.tilt import TiltCorrection
from cytodxrx.design import (
    BarcodeColumns,
    PlatemapColumns,
    build_experiment_design,
    read_platemaps,
)
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PLATE_384

PCCMA = Path(os.environ.get("CYTODXRX_PCCMA_DIR", "/nonexistent"))
BARCODE_COLUMNS = {
    "CHP-134": BarcodeColumns("Plate Barcode", "File Name"),
    "SK-N-AS": BarcodeColumns("Plate_Barcode", "File_Name"),
}
TOLERANCE = 1e-6
"""pccma stored its tables as float32, about 6e-8 relative precision."""

pytestmark = [
    pytest.mark.equivalence,
    pytest.mark.skipif(
        not PCCMA.is_dir(), reason="set CYTODXRX_PCCMA_DIR to the pccma repository"
    ),
]


class PccmaTilt(TiltCorrection):
    """The tilt as pccma fitted it: replicates grouped by the BRD compound id."""

    def __init__(self) -> None:
        super().__init__(compound_pattern=r"^(BRD-[A-Za-z]\d+)")


def _key(table: pd.DataFrame) -> pd.MultiIndex:
    plates = table["Metadata_Plate"].astype(str).str.replace(" ", "_", regex=False)
    return pd.MultiIndex.from_arrays([plates, table["Metadata_Well"]])


@pytest.mark.parametrize("screen", ["CHP-134", "SK-N-AS"])
def test_cytodxrx_reproduces_the_pccma_correction(
    screen: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = PCCMA / f"{screen}_repo1_screen" / "0.download_data" / "metadata"
    bulk = (
        PCCMA
        / f"{screen}_repo1_screen"
        / "3.process_features"
        / "data"
        / "bulk_profiles"
    )
    final = PCCMA / "final_bulk_profiles" / screen
    paths = sorted(bulk.glob("*_bulk_aggregated.parquet"))
    if not paths or not final.is_dir():
        pytest.skip(f"no pccma data for {screen}")

    wells = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    wells["Metadata_Plate"] = wells["Metadata_Plate"].str.replace(" ", "_", regex=False)
    wells = wells[
        wells["Metadata_Batch_Id"].notna() | wells["Metadata_Solvent"].notna()
    ]
    wells = wells.reset_index(drop=True)
    features = [c for c in wells.columns if not c.startswith("Metadata_")]
    finite = np.isfinite(wells[features].to_numpy(float)).all(axis=0)
    features = [f for f, keep in zip(features, finite, strict=True) if keep]
    counts = pd.read_csv(final / f"{screen}_repo1_screen_well_cell_counts.csv")
    counts = counts.drop_duplicates(["Metadata_Plate", "Metadata_Well"]).set_index(
        _key(counts)
    )
    wells["Metadata_Cell_Count"] = counts["n_cells"].reindex(_key(wells)).to_numpy()

    barcode_columns = BARCODE_COLUMNS[screen]
    barcodes, platemaps = read_platemaps(
        metadata / "barcode_platemap.csv", metadata, barcode_columns
    )
    barcodes[barcode_columns.plate] = barcodes[barcode_columns.plate].str.replace(
        " ", "_"
    )
    design = build_experiment_design(
        barcodes,
        platemaps,
        384,
        barcode_columns,
        PlatemapColumns("Well_Position", "Batch_Id", solvent="Solvent"),
    )
    experiment = Experiment(PLATE_384, design)

    correction_registry._load_builtin_corrections()
    monkeypatch.setitem(correction_registry._REGISTRY, "tilt", PccmaTilt)
    run = run_corrections(
        wells,
        experiment,
        features,
        ["control_column_offset", "control_interior_offset", "cell_count", "tilt"],
        cell_count_column="Metadata_Cell_Count",
        apply_when=lambda _name, _evidence: True,
        correction_options={
            "cell_count": {"mode": "observed"},
            # pccma matched the outer columns onto the compound wells
            "control_interior_offset": {"reference": "compounds"},
        },
    )

    shift_table = pd.read_parquet(
        final / f"{screen}_repo1_screen_correction_well_shift.parquet"
    )
    effects_table = pd.read_parquet(
        final / f"{screen}_repo1_screen_correction_well_effects.parquet"
    )
    corrected = [c for c in shift_table.columns if not c.startswith("Metadata_")]
    assert set(np.array(features)[run.scaled_features]) == set(corrected)
    columns = [features.index(feature) for feature in corrected]
    rows = _key(shift_table).get_indexer(_key(wells))
    assert (rows >= 0).all()

    shift = (
        run.result("control_column_offset").shift
        + run.result("control_interior_offset").shift
    )
    effects = -(run.result("cell_count").shift + run.result("tilt").shift)
    for mine, table in ((shift, shift_table), (effects, effects_table)):
        expected = table[corrected].to_numpy(float)[rows]
        scale = np.abs(expected).max(axis=0) + 1e-12
        assert np.max(np.abs(mine[:, columns] - expected) / scale) < TOLERANCE

    amplitudes = pd.read_csv(
        final / f"{screen}_repo1_screen_correction_layout_amplitudes.csv"
    )
    mine = run.result("tilt").parameters["amplitudes"]
    assert mine["raw_amplitude"].to_numpy() == pytest.approx(
        amplitudes["raw_amplitude"].to_numpy(), rel=1e-9
    )
    assert mine["standard_error"].to_numpy() == pytest.approx(
        amplitudes["se"].to_numpy(), rel=1e-9
    )
    assert mine["amplitude"].to_numpy() == pytest.approx(
        amplitudes["amplitude"].to_numpy(), rel=1e-9
    )
