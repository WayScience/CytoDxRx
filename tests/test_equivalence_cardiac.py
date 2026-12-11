"""Equivalence with the cardiac fibrosis screen's position correction (step 3a).

The screen fitted its tilt on the medians of normalized single cells, with
least squares and a winsorized refit, one least-squares amplitude per platemap,
replicates averaged per platemap and well, compound wells with at least 50 cells,
and the full map applied to every well (see that repository's
``utils/position_correction_utils.py``). `cytodxrx.corrections.tilt.TiltCorrection`
has options for each of these choices. This test fits the tilt with them on the
screen's cached well medians and compares it with the fit the screen saved.
It needs that repository and is skipped without it:

    export CYTODXRX_CARDIAC_DIR=/path/to/cardiac_fibrosis_rescue_screen_profiling
    uv run pytest -m equivalence

The validation plates of that screen were fitted with one effect per group of
wells and a ridge penalty, which CytoDxRx does not implement.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytodxrx.correction import CorrectionContext
from cytodxrx.corrections.tilt import TiltCorrection
from cytodxrx.plate import row_index

CARDIAC = Path(os.environ.get("CYTODXRX_CARDIAC_DIR", "/nonexistent"))
FIT_DIR = CARDIAC / "4.image_based_profiling" / "3a.position_correction"
METADATA = ["plate", "platemap", "well", "treatment", "cell_type", "n"]
CONTROLS = ("DMSO", "TGFRi")
ROWS = "BCDEFG"
TOLERANCE = 1e-5
"""The screen stored its map as float32, about 6e-8 relative precision per term."""

pytestmark = [
    pytest.mark.equivalence,
    pytest.mark.skipif(
        not (FIT_DIR / "well_medians.parquet").exists(),
        reason="set CYTODXRX_CARDIAC_DIR to the cardiac fibrosis profiling repository",
    ),
]


def _saved_effect(wells: pd.DataFrame) -> np.ndarray:
    """The effect of every well from the saved fit, as the screen computed it."""
    saved = np.load(FIT_DIR / "position_correction_fit.npz", allow_pickle=False)
    coef = saved["coef"].astype(float)
    center = saved["center"].astype(float)
    amplitude = dict(
        zip(
            saved["amplitude_platemaps"].tolist(),
            saved["amplitude_values"].tolist(),
            strict=True,
        )
    )
    rows = np.array([ROWS.index(well[0]) for well in wells["well"]])
    columns = np.array([int(well[1:]) - 2 for well in wells["well"]])
    design = np.zeros((len(rows), len(ROWS) + 9))
    design[np.arange(len(rows)), rows] = 1.0
    later = columns > 0
    design[np.where(later)[0], len(ROWS) + columns[later] - 1] = 1.0
    scale = np.array([amplitude[p] for p in wells["platemap"]])[:, None]
    return scale * (design @ coef - center)


def test_cytodxrx_reproduces_the_cardiac_screen_tilt() -> None:
    wells = pd.read_parquet(FIT_DIR / "well_medians.parquet")
    features = [column for column in wells.columns if column not in METADATA]
    role = np.where(wells["treatment"].isin(CONTROLS), "control", "compound")
    context = CorrectionContext(
        features=tuple(features),
        plate=wells["plate"].astype(str).to_numpy(),
        well=wells["well"].to_numpy(),
        role=role,
        row=np.array([row_index(well[0]) for well in wells["well"]]),
        column=np.array([int(well[1:]) for well in wells["well"]]),
        compound=np.where(role == "compound", wells["treatment"], None),
        plate_layout=wells["platemap"].to_numpy(),
        cell_count=wells["n"].to_numpy(dtype=float),
        n_rows=8,
        n_columns=12,
    )
    tilt = TiltCorrection(
        map_method="winsorized_least_squares",
        amplitude_method="least_squares",
        replicate_grouping="layout_well",
        control_effect="full_map",
        min_cells=50,
    )
    fitted = tilt.fit(wells[features].to_numpy(dtype=np.float64), context)

    expected = _saved_effect(wells)
    effect = -fitted.shift
    scale = np.abs(expected).max(axis=0) + 1e-12
    assert np.max(np.abs(effect - expected) / scale) < TOLERANCE

    mine = fitted.parameters["amplitudes"].sort_values("Metadata_Plate_Layout")
    saved = pd.read_csv(FIT_DIR / "results" / "platemap_amplitudes.csv").sort_values(
        "platemap"
    )
    assert mine["Metadata_Plate_Layout"].tolist() == saved["platemap"].tolist()
    for column, saved_column in (
        ("raw_amplitude", "raw_amplitude"),
        ("standard_error", "standard_error"),
        ("amplitude", "shrunk_amplitude"),
    ):
        assert mine[column].to_numpy() == pytest.approx(
            saved[saved_column].to_numpy(), rel=1e-6
        )
