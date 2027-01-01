"""Rank-preserving matching and quantile normalization (Bolstad et al. 2003)."""

from collections.abc import Sequence

import numpy as np


def rank_averaged_reference(groups: Sequence[np.ndarray]) -> np.ndarray:
    """Build a rank-averaged reference distribution across groups (Bolstad et al. 2003).

    Each group is sorted along the wells axis, interpolated onto a common
    percentile grid of length ``max(len(g) for g in groups)``, and averaged
    across groups. Unlike pooling raw values from shifted groups, averaging
    sorted quantiles removes location offsets without creating a bimodal
    mixture distribution.

    Parameters
    ----------
    groups : sequence of numpy.ndarray
        Non-empty arrays of shape ``(n_wells, n_features)``.

    Returns
    -------
    numpy.ndarray
        Sorted reference array of shape ``(max_wells, n_features)``.
    """
    n_grid = max(group.shape[0] for group in groups)
    n_features = groups[0].shape[1]
    grid = (np.arange(n_grid) + 0.5) / n_grid
    total = np.zeros((n_grid, n_features), dtype=float)
    for group in groups:
        sorted_group = np.sort(group, axis=0)
        if group.shape[0] == n_grid:
            total += sorted_group
        else:
            src = (np.arange(group.shape[0]) + 0.5) / group.shape[0]
            for feature in range(n_features):
                total[:, feature] += np.interp(grid, src, sorted_group[:, feature])
    return total / len(groups)


def match_to_reference(values: np.ndarray, reference_sorted: np.ndarray) -> np.ndarray:
    """Map values onto an empirical distribution, keeping their rank order.

    The value of rank ``k`` among ``n`` (counted from 0) sits at the percentile
    ``(k + 0.5) / n`` and is replaced by the reference value at that percentile,
    interpolated linearly between the reference values at ``(j + 0.5) / m``.
    Tied values get distinct ranks in their order of appearance (stable sort).

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features to map.
    reference_sorted : numpy.ndarray
        Reference wells by features, sorted along the wells axis.

    Returns
    -------
    numpy.ndarray
        The mapped values, with the shape of ``values``.
    """
    n_values = values.shape[0]
    n_reference = reference_sorted.shape[0]
    percentile = (np.arange(n_values) + 0.5) / n_values
    reference_percentile = (np.arange(n_reference) + 0.5) / n_reference
    mapped = np.empty_like(values, dtype=float)
    order = np.argsort(values, axis=0, kind="mergesort")
    for feature in range(values.shape[1]):
        # the k-th smallest value takes the reference value at percentile k
        target = np.interp(
            percentile, reference_percentile, reference_sorted[:, feature]
        )
        mapped[order[:, feature], feature] = target
    return mapped
