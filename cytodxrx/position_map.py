"""Row-plus-column maps of position effects, their amplitudes and shrinkage.

These are the numerical pieces of the tilt correction, also used by the cell-count
correction (its ``technical`` mode fits a map of cell counts):

- `compound_profiles` averages replicate compound wells into one profile per
  compound and position;
- `backfit_median_map` and `winsorized_least_squares_map` fit an additive
  row-plus-column map (`RowColumnMap`) per feature;
- `weighted_median_slope` and `least_squares_slope` find the scale (amplitude) at
  which a map matches a set of profiles;
- `shrink_amplitude` pulls one plate layout's amplitude toward the others.
"""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import pandas as pd

from cytodxrx.correction import CorrectionContext
from cytodxrx.decision_rules import MAD_TO_STANDARD_DEVIATION, TILT_BACKFIT_ITERATIONS
from cytodxrx.group_statistics import center_within_groups

WINSOR_ROBUST_DEVIATIONS = 3.0


@dataclass(frozen=True)
class RowColumnMap:
    """An additive row-plus-column map for every feature.

    Attributes
    ----------
    row_level : numpy.ndarray
        Rows by features.
    column_level : numpy.ndarray
        Columns (zero-based, all columns of the plate) by features.
    center : numpy.ndarray
        One value per feature, subtracted from every position.
    """

    row_level: np.ndarray
    column_level: np.ndarray
    center: np.ndarray

    def at(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Return the map at positions.

        Parameters
        ----------
        rows : numpy.ndarray
            Zero-based row indexes.
        columns : numpy.ndarray
            Zero-based column indexes.

        Returns
        -------
        numpy.ndarray
            Positions by features.
        """
        return self.row_level[rows] + self.column_level[columns] - self.center


def backfit_median_map(  # noqa: PLR0913, PLR0917 - a map needs its plate size
    profiles: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    n_rows: int,
    n_columns: int,
    n_iterations: int = TILT_BACKFIT_ITERATIONS,
) -> RowColumnMap:
    """Fit row and column levels by backfitting, each level the median.

    The profiles are first centered on their feature medians; each pass sets every
    row level to the median of the residuals of its row after the column levels,
    then every column level likewise.
    Rows and columns without profiles keep a level of 0.

    Parameters
    ----------
    profiles : numpy.ndarray
        Profiles by features.
    rows, columns : numpy.ndarray
        Zero-based row and column index of each profile.
    n_rows, n_columns : int
        The number of rows and columns of the plate.
    n_iterations : int, optional
        The number of passes.

    Returns
    -------
    RowColumnMap
        The levels, with a center of 0.
    """
    residual = profiles - np.median(profiles, axis=0)
    row_level = np.zeros((n_rows, profiles.shape[1]))
    column_level = np.zeros((n_columns, profiles.shape[1]))
    row_groups = [(k, rows == k) for k in range(n_rows) if (rows == k).any()]
    column_groups = [
        (k, columns == k) for k in range(n_columns) if (columns == k).any()
    ]
    for _ in range(n_iterations):
        without_columns = residual - column_level[columns]
        for k, members in row_groups:
            row_level[k] = np.median(without_columns[members], axis=0)
        without_rows = residual - row_level[rows]
        for k, members in column_groups:
            column_level[k] = np.median(without_rows[members], axis=0)
    # Center present row and column levels separately (Tukey 1977 median polish
    # identifiability), absorbing any constant into center so row_level alone
    # carries no column offset.
    present_rows = [k for k, _ in row_groups]
    present_columns = [k for k, _ in column_groups]
    row_shift = (
        np.median(row_level[present_rows], axis=0)
        if present_rows
        else np.zeros(profiles.shape[1])
    )
    column_shift = (
        np.median(column_level[present_columns], axis=0)
        if present_columns
        else np.zeros(profiles.shape[1])
    )
    row_level[present_rows] -= row_shift
    column_level[present_columns] -= column_shift
    return RowColumnMap(row_level, column_level, -(row_shift + column_shift))


def winsorized_least_squares_map(
    profiles: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    n_rows: int,
    n_columns: int,
) -> RowColumnMap:
    """Fit row and column effects by least squares, then refit once robustly.

    The model has one indicator per row and one per column except the lowest
    column with profiles, which is the reference.
    After the first fit, residuals are clipped to three robust standard deviations
    (1.4826 times their MAD) around their median, and the model is refit.
    The center is the mean of the fitted values over the profiles, so the map
    averages to 0 over them.

    Parameters
    ----------
    profiles : numpy.ndarray
        Profiles by features.
    rows, columns : numpy.ndarray
        Zero-based row and column index of each profile.
    n_rows, n_columns : int
        The number of rows and columns of the plate.

    Returns
    -------
    RowColumnMap
        The fitted levels and center.
    """
    present_rows = np.unique(rows)
    present_columns = np.unique(columns)
    reference = present_columns[0]
    later_columns = present_columns[1:]
    design = np.zeros((len(rows), len(present_rows) + len(later_columns)))
    design[np.arange(len(rows)), np.searchsorted(present_rows, rows)] = 1.0
    later = columns != reference
    design[
        np.where(later)[0],
        len(present_rows) + np.searchsorted(later_columns, columns[later]),
    ] = 1.0
    coef = np.linalg.lstsq(design, profiles, rcond=None)[0]
    residual = profiles - design @ coef
    residual_center = np.median(residual, axis=0)
    spread = (
        MAD_TO_STANDARD_DEVIATION
        * np.median(np.abs(residual - residual_center), axis=0)
        + 1e-9
    )
    limit = WINSOR_ROBUST_DEVIATIONS * spread
    winsorized = design @ coef + np.clip(
        residual, residual_center - limit, residual_center + limit
    )
    coef = np.linalg.lstsq(design, winsorized, rcond=None)[0]
    row_level = np.zeros((n_rows, profiles.shape[1]))
    column_level = np.zeros((n_columns, profiles.shape[1]))
    row_level[present_rows] = coef[: len(present_rows)]
    column_level[later_columns] = coef[len(present_rows) :]
    # Enforce sum-to-zero centering on present rows and present columns so
    # row_level carries no reference-column offset when applied alone.
    row_mean = row_level[present_rows].mean(axis=0)
    column_mean = column_level[present_columns].mean(axis=0)
    row_level[present_rows] -= row_mean
    column_level[present_columns] -= column_mean
    center = (design @ coef).mean(axis=0) - row_mean - column_mean
    return RowColumnMap(row_level, column_level, center)


def weighted_median_slope(profiles: np.ndarray, map_values: np.ndarray) -> float:
    """Return the scale at which a map matches profiles, robust to heavy tails.

    Per feature, the least-squares slope of the profiles on the map; the result is
    the median of those slopes weighted by each feature's map energy (sum of
    squared map values).

    Parameters
    ----------
    profiles, map_values : numpy.ndarray
        Profiles by features, and the map at the same positions.

    Returns
    -------
    float
        The amplitude; 0 when the map is 0 everywhere.
    """
    energy = (map_values * map_values).sum(axis=0)
    usable = energy > 0
    if not usable.any():
        return 0.0
    slope = (profiles[:, usable] * map_values[:, usable]).sum(axis=0) / energy[usable]
    weight = energy[usable]
    order = np.argsort(slope)
    cumulative = np.cumsum(weight[order])
    half = cumulative[-1] / 2
    idx = int(np.searchsorted(cumulative, half))
    if np.isclose(cumulative[idx], half, rtol=1e-12, atol=0.0) and idx + 1 < len(order):
        return float((slope[order[idx]] + slope[order[idx + 1]]) / 2)
    return float(slope[order[idx]])


def least_squares_slope(profiles: np.ndarray, map_values: np.ndarray) -> float:
    """Return the scale ``a`` that minimizes ``sum((profiles - a * map) ** 2)``.

    Parameters
    ----------
    profiles, map_values : numpy.ndarray
        Profiles by features, and the map at the same positions.

    Returns
    -------
    float
        ``sum(profiles * map) / sum(map ** 2)``, or ``0.0`` if the map is 0.
    """
    denom = float((map_values * map_values).sum())
    if denom == 0.0:
        return 0.0
    return float((profiles * map_values).sum() / denom)


_Key = TypeVar("_Key", bound=Hashable)


def shrink_amplitude(
    amplitudes: Mapping[_Key, tuple[float, float]], target: _Key
) -> float:
    r"""Shrink one unit's estimate toward the pooled mean (empirical Bayes).

    Uses the DerSimonian & Laird (1986) random-effects moment estimator for the
    between-unit variance ``tau2`` across all ``K`` units (Viechtbauer 2005):

    .. math::

        w_i = \frac{1}{\sigma_i^2}, \quad
        \bar a_w = \frac{\sum w_i a_i}{\sum w_i}, \quad
        Q = \sum w_i (a_i - \bar a_w)^2, \quad
        \tau^2 = \max\!\left(
            0, \frac{Q - (K - 1)}{\sum w_i - \sum w_i^2 / \sum w_i}
        \right)

    Then ``mu`` is the inverse-variance mean with weights ``1 / (sigma_i^2 + tau2)``,
    and the empirical Bayes posterior mean is
    ``mu + (tau2 / (tau2 + own_se^2)) * (own - mu)`` (Morris 1983).
    With fewer than three units total, or when ``own_se == 0``, the unit's own
    estimate is returned unchanged.

    Parameters
    ----------
    amplitudes : mapping
        Each unit's estimate and standard error.
    target : hashable
        The unit to shrink.

    Returns
    -------
    float
        The shrunk estimate, always between ``own`` and the pooled mean ``mu``.
    """
    own, own_se = amplitudes[target]
    if len(amplitudes) < 3 or own_se == 0:  # noqa: PLR2004 - variance needs >= 3 units
        return float(own)
    values = np.array([value[0] for value in amplitudes.values()], dtype=float)
    errors = np.array([value[1] for value in amplitudes.values()], dtype=float)
    variances_within = errors**2
    if np.all(variances_within > 0):
        weights = 1.0 / variances_within
        w_max = float(weights.max())
        scaled = weights / w_max
        s_sum = float(scaled.sum())
        fixed_mean = float(np.sum(scaled * values) / s_sum)
        q_stat = float(np.sum(weights * (values - fixed_mean) ** 2))
        # Numerically stable form of C = sum(w) - sum(w^2) / sum(w):
        # avoids catastrophic cancellation when one weight dominates.
        other_sums = np.array(
            [float(np.sum(np.delete(scaled, i))) for i in range(len(scaled))]
        )
        c_denom = w_max * float(np.sum(scaled * other_sums)) / s_sum
        tau2 = max(0.0, (q_stat - (len(values) - 1)) / c_denom) if c_denom > 0 else 0.0
    else:
        tau2 = max(0.0, float(values.var(ddof=1)) - float(np.mean(variances_within)))
    total_variances = variances_within + tau2
    if np.all(total_variances > 0):
        mean = float(np.average(values, weights=1.0 / total_variances))
    else:
        mean = float(np.mean(values[total_variances == 0]))
    weight = tau2 / (tau2 + own_se**2)
    return float(mean + weight * (own - mean))


@dataclass(frozen=True)
class CompoundProfiles:
    """Replicate-averaged compound profiles with their positions and layouts.

    Attributes
    ----------
    values : numpy.ndarray
        Profiles by features.
    rows : numpy.ndarray
        The zero-based row of each profile.
    columns : numpy.ndarray
        The zero-based column of each profile.
    layouts : numpy.ndarray
        The plate layout number of each profile.
    compounds : numpy.ndarray, optional
        The compound of each profile, when known; the held-out test leaves out
        training profiles of the held-out layout's compounds.
    kinds : numpy.ndarray, optional
        The kind of cells of each profile, when known; profiles are compared only
        within one kind.
    """

    values: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    layouts: np.ndarray
    compounds: np.ndarray | None = None
    kinds: np.ndarray | None = None


def compound_profiles(
    values: np.ndarray,
    context: CorrectionContext,
    wells: np.ndarray,
    replicate_grouping: str,
    compound_pattern: str | None = None,
) -> CompoundProfiles:
    """Average replicate compound wells into one profile per compound and position.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.
    wells : numpy.ndarray
        Indexes of the compound wells to use.
    replicate_grouping : str
        ``compound_position``: center each plate and kind of cells, then average
        per compound, row and column (in order of first appearance).
        ``layout_well``: average per plate layout and well (sorted), then center
        each plate layout and kind of cells.
        Centering within each kind of cells keeps a difference between kinds,
        which is biology, out of the map, wherever the kinds sit.
    compound_pattern : str, optional
        A regular expression whose first group is the part of the compound
        identifier to group by, for example the BRD identifier without its batch
        suffix, to group batches of one compound; by default the whole identifier.
        Used only with ``compound_position``.

    Returns
    -------
    CompoundProfiles
        The profiles, their zero-based rows and columns, their layouts, their
        compounds and their kinds of cells.
    """
    assert context.kind is not None
    if replicate_grouping == "compound_position":
        plate_centered = center_within_groups(
            values[wells], context.within_kind(context.plate)[wells]
        )
        compound = pd.Series(context.compound[wells], dtype=object)
        if compound_pattern is not None:
            compound = compound.str.extract(compound_pattern)[0].fillna(compound)
        keys = pd.DataFrame(
            {
                "compound": compound.to_numpy(),
                "row": context.row[wells],
                "column": context.column[wells],
                "kind": pd.Series(context.kind[wells], dtype=object)
                .map(str)
                .to_numpy(),
            }
        )
        # one profile per compound, position and kind of cells, numbered in order
        # of appearance (the order matters: the bootstrap draws profiles by
        # number); two kinds in one position are never averaged together
        profile_number = (
            keys.groupby(["compound", "row", "column", "kind"], sort=False)
            .ngroup()
            .to_numpy()
        )
        n_profiles = profile_number.max() + 1
        totals = np.zeros((n_profiles, plate_centered.shape[1]))
        np.add.at(totals, profile_number, plate_centered)
        averaged = totals / np.bincount(profile_number, minlength=n_profiles)[:, None]
        first_well_of_profile = (
            pd.DataFrame({"profile": profile_number, "well_index": wells})
            .drop_duplicates("profile")
            .sort_values("profile")["well_index"]
            .to_numpy()
        )
        return CompoundProfiles(
            averaged,
            context.row[first_well_of_profile],
            context.column[first_well_of_profile] - 1,
            context.plate_layout[first_well_of_profile],
            keys["compound"].to_numpy()[
                pd.Series(range(len(wells))).groupby(profile_number).first().to_numpy()
            ],
            context.kind[first_well_of_profile],
        )
    if replicate_grouping == "layout_well":
        # one profile per layout, well and kind of cells: plates of one layout
        # can hold different kinds in the same well, and those are never
        # averaged together
        frame = pd.DataFrame(values[wells])
        frame["layout"] = context.plate_layout[wells]
        frame["well"] = context.well[wells]
        frame["kind"] = pd.Series(context.kind[wells], dtype=object).map(str).to_numpy()
        averaged = frame.groupby(["layout", "well", "kind"]).mean()
        layout_and_well = averaged.index.to_frame(index=False)
        compound_of = (
            pd.DataFrame(
                {
                    "layout": context.plate_layout[wells],
                    "well": context.well[wells],
                    "compound": context.compound[wells],
                }
            )
            .drop_duplicates(["layout", "well"])
            .set_index(["layout", "well"])["compound"]
        )
        design_of = pd.DataFrame(
            {
                "compound": compound_of.loc[
                    pd.MultiIndex.from_frame(layout_and_well[["layout", "well"]])
                ].to_numpy(),
                "kind": layout_and_well["kind"].to_numpy(),
            }
        )
        # center each layout and kind of cells
        layout_and_kind = [
            layout_and_well["layout"].to_numpy(),
            layout_and_well["kind"].to_numpy(),
        ]
        averaged = pd.DataFrame(
            center_within_groups(averaged.to_numpy(dtype=float), layout_and_kind)
        )
        position = (
            pd.DataFrame(
                {
                    "well": context.well[wells],
                    "row": context.row[wells],
                    "column": context.column[wells],
                }
            )
            .drop_duplicates("well")
            .set_index("well")
        )
        return CompoundProfiles(
            averaged.to_numpy(dtype=float),
            position.loc[layout_and_well["well"], "row"].to_numpy(),
            position.loc[layout_and_well["well"], "column"].to_numpy() - 1,
            layout_and_well["layout"].to_numpy(),
            design_of["compound"].to_numpy(),
            design_of["kind"].to_numpy(),
        )
    msg = f"unknown replicate_grouping {replicate_grouping!r}"
    raise ValueError(msg)
