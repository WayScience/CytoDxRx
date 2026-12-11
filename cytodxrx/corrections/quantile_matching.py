"""Rank-preserving matching of one set of values onto a reference distribution."""

import numpy as np


def match_to_reference(values: np.ndarray, reference_sorted: np.ndarray) -> np.ndarray:
    """Map values onto an empirical distribution, keeping their rank order.

    The value of rank ``k`` among ``n`` (counted from 0) sits at the percentile
    ``(k + 0.5) / n`` and is replaced by the reference value at that percentile,
    interpolated linearly between the reference values at ``(j + 0.5) / m``.
    Tied values get distinct ranks in their order of appearance.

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
    n = values.shape[0]
    m = reference_sorted.shape[0]
    percentile = (np.arange(n) + 0.5) / n
    reference_percentile = (np.arange(m) + 0.5) / m
    mapped = np.empty_like(values, dtype=float)
    order = np.argsort(values, axis=0, kind="quicksort")
    for feature in range(values.shape[1]):
        target = np.interp(
            percentile, reference_percentile, reference_sorted[:, feature]
        )
        mapped[order[:, feature], feature] = target
    return mapped
