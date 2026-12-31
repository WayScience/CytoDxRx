"""Tests for robust plate scaling."""

import numpy as np
import pytest

from cytodxrx.exceptions import ExperimentError
from cytodxrx.plate_scaling import fit_plate_scale, variant_features


def test_scale_is_the_median_and_scaled_mad_of_the_controls() -> None:
    # Controls 1, 2, 3, 4, 10: median 3, deviations 2, 1, 0, 1, 7, MAD 1, scale 1.4826.
    # The compound well (100) does not count.
    values = np.array([[1.0], [2.0], [3.0], [4.0], [10.0], [100.0]])
    plates = np.array(["P"] * 6)
    is_control = np.array([True] * 5 + [False])
    scale = fit_plate_scale(values, plates, is_control)
    assert scale.center.tolist() == [[3.0]]
    assert scale.scale.tolist() == [[pytest.approx(1.4826)]]
    assert scale.to_scaled(np.array([[4.4826]]), np.array(["P"]))[
        0, 0
    ] == pytest.approx(1.0)
    assert scale.shift_to_original(np.array([[2.0]]), np.array(["P"]))[
        0, 0
    ] == pytest.approx(2.9652)


def test_features_that_do_not_vary_on_every_plate_are_flagged() -> None:
    # f0 varies on both plates; f1 is constant on plate Q; f2 is a signed
    # feature with median 0 and MAD 1 on plate P (must be kept).
    values = np.array(
        [
            [1.0, 1.0, -1.0],
            [2.0, 2.0, 0.0],
            [3.0, 3.0, 1.0],
            [1.0, 5.0, 1.0],
            [2.0, 5.0, 2.0],
            [3.0, 5.0, 3.0],
        ]
    )
    plates = np.array(["P", "P", "P", "Q", "Q", "Q"])
    assert variant_features(values, plates, np.ones(6, dtype=bool)).tolist() == [
        True,
        False,
        True,
    ]


def test_singleton_control_strata_do_not_force_mad_to_zero() -> None:
    # 4 replicated DMSO wells (spread 1.4826) plus 5 singleton controls.
    values = np.array(
        [[0.0], [1.0], [2.0], [3.0], [10.0], [20.0], [30.0], [40.0], [50.0]]
    )
    plates = np.array(["P"] * 9)
    is_control = np.ones(9, dtype=bool)
    stratum = np.array(["DMSO"] * 4 + [f"S{i}" for i in range(5)])
    assert variant_features(values, plates, is_control, stratum=stratum).tolist() == [
        True
    ]
    scale = fit_plate_scale(values, plates, is_control, stratum=stratum)
    assert float(scale.scale[0, 0]) == pytest.approx(1.4826)


def test_a_plate_needs_three_controls() -> None:
    with pytest.raises(ExperimentError, match="fewer than 3"):
        fit_plate_scale(np.zeros((2, 1)), np.array(["P", "P"]), np.array([True, True]))
