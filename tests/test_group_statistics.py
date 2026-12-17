"""Tests for statistics within groups of wells, worked out by hand."""

import numpy as np
import pytest

from cytodxrx.group_statistics import center_within_groups, clip_to_group_quantiles
from cytodxrx.permutation_tests import between_group_share_test, permutation_evidence


@pytest.mark.parametrize(
    ("values", "groups", "expected"),
    [
        # group a has mean 2, group b mean 10
        ([1.0, 3.0, 9.0, 11.0], [np.array(["a", "a", "b", "b"])], [-1, 1, -1, 1]),
        # two keys: (a, 1) and (a, 2) are separate groups of one well each
        (
            [1.0, 3.0, 9.0, 11.0],
            [np.array(["a", "a", "b", "b"]), np.array([1, 2, 1, 1])],
            [0, 0, -1, 1],
        ),
    ],
    ids=["one key", "two keys"],
)
def test_center_within_groups(values, groups, expected) -> None:  # noqa: ANN001
    assert center_within_groups(np.array(values), groups) == pytest.approx(expected)


def test_center_within_groups_keeps_features_apart() -> None:
    values = np.array([[1.0, 10.0], [3.0, 30.0]])
    centered = center_within_groups(values, np.array(["p", "p"]))
    assert centered.tolist() == [[-1.0, -10.0], [1.0, 10.0]]


def test_clip_to_group_quantiles() -> None:
    # Group a holds 0 to 10: its 10th and 90th percentiles are 1 and 9 (linear),
    # so 0 and 10 are clipped; group b holds one value and is left as it is.
    values = np.array([*range(11), 50.0], dtype=float)
    groups = np.array(["a"] * 11 + ["b"])
    clipped = clip_to_group_quantiles(values, groups, (0.1, 0.9))
    assert clipped.tolist() == [1.0, *range(1, 10), 9.0, 50.0]


def test_permutation_evidence_counts_ties_as_at_least_as_large() -> None:
    # Null statistics 1, 2, 3, 4 and observed 3: two are at least as large, so
    # p = (1 + 2) / (1 + 4) = 0.6.
    evidence = permutation_evidence(3.0, np.array([1.0, 2.0, 3.0, 4.0]), "test")
    assert evidence.p_value == pytest.approx(0.6)
    assert evidence.null_mean == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("values", "expected_share"),
    [
        # groups identical: no variance between them
        ([[1.0], [2.0], [1.0], [2.0]], 0.0),
        # groups 0, 0 and 4, 4: all variance lies between them
        ([[0.0], [0.0], [4.0], [4.0]], 1.0),
    ],
    ids=["same groups", "separated groups"],
)
def test_between_group_share(values, expected_share) -> None:  # noqa: ANN001
    evidence = between_group_share_test(
        np.array(values),
        np.array(["x", "x", "y", "y"]),
        np.array(["plate"] * 4),
        "share",
        n_permutations=20,
    )
    assert evidence.statistic == pytest.approx(expected_share)
