"""Tests for row-plus-column maps, amplitudes and shrinkage.

Expected values are worked out by hand in the comments.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cytodxrx.position_map import (
    backfit_median_map,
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
    # Others 1.0 and 2.0 with standard errors 0.1: variance 0.5, mean squared error
    # 0.01, tau2 0.49, equal weights so the mean is 1.5. Own 3.0 with error 0.7:
    # weight 0.49 / (0.49 + 0.49) = 0.5, so 1.5 + 0.5 * 1.5 = 2.25.
    amplitudes = {"a": (1.0, 0.1), "b": (2.0, 0.1), "c": (3.0, 0.7)}
    assert shrink_amplitude(amplitudes, "c") == pytest.approx(2.25)
    assert shrink_amplitude({"a": (1.0, 0.1), "c": (3.0, 0.7)}, "c") == 3.0


estimates = st.tuples(st.floats(-5, 5), st.floats(0.01, 2))


@settings(deadline=None, max_examples=200)
@given(st.lists(estimates, min_size=3, max_size=8))
def test_a_shrunk_amplitude_lies_between_its_own_and_the_shared_value(
    values: list[tuple[float, float]],
) -> None:
    amplitudes = dict(enumerate(values))
    others = np.array([v for k, v in amplitudes.items() if k != 0])
    tau2 = max(0.0, others[:, 0].var(ddof=1) - np.mean(others[:, 1] ** 2))
    shared = np.average(others[:, 0], weights=1 / (others[:, 1] ** 2 + tau2))
    own = amplitudes[0][0]
    shrunk = shrink_amplitude(amplitudes, 0)
    assert min(own, shared) - 1e-9 <= shrunk <= max(own, shared) + 1e-9
