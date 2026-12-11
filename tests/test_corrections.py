"""Tests of the corrections on small cases worked out by hand."""

import numpy as np
import pytest

from cytodxrx.correction import CorrectionContext
from cytodxrx.corrections.cell_count import CellCountAdjustment
from cytodxrx.corrections.control_columns import (
    ControlColumnAlignment,
    ControlInteriorMatching,
)
from cytodxrx.corrections.quantile_matching import match_to_reference


def _context(  # noqa: PLR0917 - one argument per column of the design
    plate: list[str],
    role: list[str],
    column: list[int],
    row: list[int] | None = None,
    layout: list[int] | None = None,
    cell_count: list[float] | None = None,
) -> CorrectionContext:
    n = len(plate)
    return CorrectionContext(
        features=("f",),
        plate=np.array(plate),
        well=np.array([f"A{c:02d}" for c in column]),
        role=np.array(role),
        row=np.array(row or [0] * n),
        column=np.array(column),
        compound=np.array(
            [f"x{i}" if r == "compound" else None for i, r in enumerate(role)]
        ),
        plate_layout=np.array(layout or [1] * n),
        cell_count=np.array(cell_count, dtype=float)
        if cell_count
        else np.full(n, np.nan),
        n_rows=8,
        n_columns=12,
    )


def test_matching_keeps_ranks_and_interpolates_percentiles() -> None:
    # Ranks of 3, 1, 2 sit at percentiles 5/6, 1/6, 1/2. The reference 10, 20, 30, 40
    # sits at 1/8, 3/8, 5/8, 7/8, so 1/6 maps to 10 + (1/6 - 1/8) / (1/4) * 10 =
    # 11.667, 1/2 to 25 and 5/6 to 38.333.
    mapped = match_to_reference(
        np.array([[3.0], [1.0], [2.0]]), np.array([[10.0], [20.0], [30.0], [40.0]])
    )
    assert mapped[:, 0] == pytest.approx([38.3333333, 11.6666667, 25.0])


def test_control_columns_are_mapped_onto_the_pooled_controls() -> None:
    # Column 2 holds 0 and 1, column 11 holds 10 and 11; pooled 0, 1, 10, 11 at
    # percentiles 1/8 to 7/8. Two wells sit at 1/4 and 3/4, which map to 0.5 and
    # 10.5, so column 2 moves by 0.5 and 9.5 and column 11 by -9.5 and -0.5.
    context = _context(["P"] * 5, ["control"] * 4 + ["compound"], [2, 2, 11, 11, 5])
    values = np.array([[0.0], [1.0], [10.0], [11.0], [99.0]])
    shift = ControlColumnAlignment().fit(values, context).shift[:, 0]
    assert shift == pytest.approx([0.5, 9.5, -9.5, -0.5, 0.0])


def test_an_outer_column_is_mapped_onto_its_layouts_compounds() -> None:
    # Column 2 (no compounds) holds 0 and 100; the compounds 1, 2, 3, 4 are the
    # reference, so 0 and 100 map to 1.5 and 3.5.
    context = _context(
        ["P"] * 6, ["control", "control"] + ["compound"] * 4, [2, 2, 5, 5, 6, 6]
    )
    values = np.array([[0.0], [100.0], [1.0], [2.0], [3.0], [4.0]])
    shift = ControlInteriorMatching().fit(values, context).shift[:, 0]
    assert shift == pytest.approx([1.5, -96.5, 0, 0, 0, 0])


def test_cell_count_slope_and_effect() -> None:
    # Controls in one column with log counts 1, 2, 3 and values twice the centered
    # log count: the slope is 2. Compounds with log counts 1, 2, 3 are centered to
    # -1, 0, 1 and clipped to the plate's 5th and 95th percentiles (-0.9 and 0.9), so
    # their shifts are -2 * z = 1.8, 0, -1.8. Controls get -2 * (-0.9, 0, 0.9).
    e = np.e
    context = _context(
        ["P"] * 6,
        ["control"] * 3 + ["compound"] * 3,
        [2, 2, 2, 5, 6, 7],
        cell_count=[e, e**2, e**3, e, e**2, e**3],
    )
    values = np.array([[-2.0], [0.0], [2.0], [5.0], [5.0], [5.0]])
    fitted = CellCountAdjustment(mode="observed").fit(values, context)
    assert fitted.parameters["slopes"]["slope"].tolist() == pytest.approx([2.0])
    assert fitted.shift[:, 0] == pytest.approx([1.8, 0.0, -1.8, 1.8, 0.0, -1.8])


def test_wells_without_a_count_are_not_corrected() -> None:
    e = np.e
    context = _context(
        ["P"] * 4,
        ["control"] * 3 + ["compound"],
        [2, 2, 2, 5],
        cell_count=[e, e**2, e**3, np.nan],
    )
    fitted = CellCountAdjustment(mode="observed").fit(
        np.array([[-2.0], [0.0], [2.0], [7.0]]), context
    )
    assert fitted.shift[3, 0] == 0.0
    assert any("1 wells have no cell count" in note for note in fitted.notes)


def test_by_default_the_cell_count_is_not_adjusted() -> None:
    e = np.e
    context = _context(
        ["P"] * 3, ["control"] * 3, [2, 2, 2], cell_count=[e, e**2, e**3]
    )
    with pytest.raises(ValueError, match="not adjusted"):
        CellCountAdjustment().fit(np.zeros((3, 1)), context)
    with pytest.raises(ValueError, match="not one of"):
        CellCountAdjustment(mode="sometimes")
