"""Statistics within groups of wells, shared by the corrections and the report."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def center_within_groups(
    values: np.ndarray, groups: np.ndarray | Sequence[np.ndarray]
) -> np.ndarray:
    """Subtract the mean of each group from its members.

    Parameters
    ----------
    values : numpy.ndarray
        One value per well, or wells by features.
    groups : numpy.ndarray or sequence of numpy.ndarray
        The group of each well, or several arrays whose combination is the group
        (such as plate and column).

    Returns
    -------
    numpy.ndarray
        The values minus their group means, with the shape of ``values``.
    """
    keys = list(groups) if isinstance(groups, (list, tuple)) else [groups]
    frame = pd.DataFrame(values)
    means = frame.groupby(keys).transform("mean").to_numpy()
    return values - means.reshape(np.shape(values))


def clip_to_group_quantiles(
    values: np.ndarray, groups: np.ndarray, quantiles: tuple[float, float]
) -> np.ndarray:
    """Clip one value per well to the given quantiles of its group.

    Parameters
    ----------
    values : numpy.ndarray
        One value per well.
    groups : numpy.ndarray
        The group of each well, such as its plate.
    quantiles : tuple of float
        The lower and upper quantile, such as ``(0.05, 0.95)``.

    Returns
    -------
    numpy.ndarray
        The clipped values.
    """
    low, high = quantiles
    limits = pd.Series(values).groupby(groups).quantile([low, high]).unstack()
    lower = pd.Series(groups).map(limits[low]).to_numpy()
    upper = pd.Series(groups).map(limits[high]).to_numpy()
    return np.clip(values, lower, upper)
