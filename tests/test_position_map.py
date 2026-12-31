"""Tests for row-plus-column maps, amplitudes and shrinkage.

Expected values are worked out by hand in the comments.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cytodxrx.correction import CorrectionContext
from cytodxrx.position_map import (
    backfit_median_map,
    compound_profiles,
    least_squares_slope,
    shrink_amplitude,
    weighted_median_slope,
    winsorized_least_squares_map,
)


def test_additive_data_give_back_their_row_and_column_differences() -> None:
    rng = np.random.default_rng(0)
    rows, columns = np.meshgrid(np.arange(4), np.arange(5), indexing="ij")
    rows, columns = rows.ravel(), columns.ravel()
    row_effect, column_effect = rng.normal(size=(4, 2)), rng.normal(size=(5, 2))
    profiles = row_effect[rows] + column_effect[columns]
    for tilt_map in (
        backfit_median_map(profiles, rows, columns, 4, 5),
        winsorized_least_squares_map(profiles, rows, columns, 4, 5),
    ):
        fitted = tilt_map.at(rows, columns)
        assert fitted - fitted.mean(axis=0) == pytest.approx(
            profiles - profiles.mean(axis=0)
        )


@pytest.mark.parametrize("slope", [weighted_median_slope, least_squares_slope])
def test_the_amplitude_of_a_doubled_map_is_two(slope) -> None:  # noqa: ANN001
    map_values = np.array([[1.0, -2.0], [-1.0, 2.0], [0.5, 0.0]])
    assert slope(2 * map_values, map_values) == pytest.approx(2.0)


def test_shrinkage_by_hand() -> None:
    # DerSimonian-Laird random-effects shrinkage across all three units:
    # a=1.0 (se=0.1), b=2.0 (se=0.1), c=3.0 (se=0.7) -> shrunk c = 2.4167.
    amplitudes = {"a": (1.0, 0.1), "b": (2.0, 0.1), "c": (3.0, 0.7)}
    assert shrink_amplitude(amplitudes, "c") == pytest.approx(2.4166667, rel=1e-5)
    assert shrink_amplitude({"a": (1.0, 0.1), "c": (3.0, 0.7)}, "c") == 3.0
    assert (
        shrink_amplitude({"a": (1.0, 0.0), "b": (1.0, 0.1), "c": (1.0, 0.1)}, "a")
        == 1.0
    )
    # Near-zero positive SE alongside noisy units must not cancel C to zero.
    stable = shrink_amplitude(
        {"a": (1.0, 1e-10), "b": (2.0, 0.1), "c": (3.0, 0.1)}, "c"
    )
    assert stable == pytest.approx(2.992010596, rel=1e-5)


def test_weighted_median_slope_is_scale_invariant_for_small_weights() -> None:
    map_values = np.array([[-3.0, -1.0], [3.0, 1.0]]) * 1e-5
    profiles = map_values * np.array([1.0, 9.0])
    assert weighted_median_slope(profiles, map_values) == pytest.approx(1.0)


estimates = st.tuples(st.floats(-5, 5), st.floats(0.01, 2))


@settings(deadline=None, max_examples=200)
@given(st.lists(estimates, min_size=3, max_size=8))
def test_a_shrunk_amplitude_lies_between_its_own_and_the_shared_value(
    values: list[tuple[float, float]],
) -> None:
    amplitudes = dict(enumerate(values))
    arr = np.array(values, dtype=float)
    w = 1.0 / (arr[:, 1] ** 2)
    w_sum = float(w.sum())
    fixed = float(np.sum(w * arr[:, 0]) / w_sum)
    q = float(np.sum(w * (arr[:, 0] - fixed) ** 2))
    c = w_sum - float(np.sum(w**2)) / w_sum
    tau2 = max(0.0, (q - (len(arr) - 1)) / c) if c > 0 else 0.0
    shared = float(np.average(arr[:, 0], weights=1.0 / (arr[:, 1] ** 2 + tau2)))
    own = amplitudes[0][0]
    shrunk = shrink_amplitude(amplitudes, 0)
    assert min(own, shared) - 1e-9 <= shrunk <= max(own, shared) + 1e-9


@pytest.mark.parametrize("grouping", ["layout_well", "compound_position"])
def test_kinds_of_cells_in_one_well_are_never_averaged(grouping: str) -> None:
    # One layout on two plates whose platemaps put the kinds of cells
    # differently in the same four wells: A, A, B, B on the first plate and
    # A, B, A, B on the second. Kind A reads 0 and kind B 10, with no position
    # effect. Averaged across kinds, the wells would read 0, 5, 5, 10 and look
    # like a position pattern; kept apart, every profile is 0 after centering.
    kind = ["A", "A", "B", "B", "A", "B", "A", "B"]
    context = CorrectionContext(
        features=("f",),
        plate=np.array(["P1"] * 4 + ["P2"] * 4),
        well=np.array(["A03", "A04", "A05", "A06"] * 2),
        role=np.array(["compound"] * 8),
        row=np.zeros(8, dtype=int),
        column=np.array([3, 4, 5, 6] * 2),
        compound=np.array(["K1", "K2", "K3", "K4"] * 2, dtype=object),
        plate_layout=np.zeros(8, dtype=int),
        cell_count=np.full(8, np.nan),
        n_rows=8,
        n_columns=12,
        kind=np.array(kind, dtype=object),
    )
    values = np.array([[0.0 if k == "A" else 10.0] for k in kind])
    profiles = compound_profiles(values, context, np.arange(8), grouping)
    assert np.allclose(profiles.values, 0.0)
    # one profile per well (or compound) and kind: six pairs, not four wells
    assert len(profiles.values) == 6
    assert sorted(set(profiles.kinds)) == ["A", "B"]
