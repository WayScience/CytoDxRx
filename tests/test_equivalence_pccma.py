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

import numpy as np
import pandas as pd
import pytest
from large_data import PCCMA_DIR, pccma_key, pccma_screen

from cytodxrx import correction_registry
from cytodxrx.correction_pipeline import run_corrections
from cytodxrx.corrections.tilt import TiltCorrection

TOLERANCE = 1e-6
"""pccma stored its tables as float32, about 6e-8 relative precision."""

pytestmark = [
    pytest.mark.equivalence,
    pytest.mark.skipif(
        not PCCMA_DIR.is_dir(), reason="set CYTODXRX_PCCMA_DIR to the pccma repository"
    ),
]


class PccmaTilt(TiltCorrection):
    """The tilt as pccma fitted it: replicates grouped by the BRD compound id."""

    def __init__(self) -> None:
        super().__init__(compound_pattern=r"^(BRD-[A-Za-z]\d+)")


@pytest.mark.parametrize("screen", ["CHP-134", "SK-N-AS"])
def test_cytodxrx_reproduces_the_pccma_correction(
    screen: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen_data = pccma_screen(screen)
    if screen_data is None:
        pytest.skip(f"no pccma data for {screen}")
    wells, experiment, features = screen_data
    final = PCCMA_DIR / "final_bulk_profiles" / screen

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
    rows = pccma_key(shift_table).get_indexer(pccma_key(wells))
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
