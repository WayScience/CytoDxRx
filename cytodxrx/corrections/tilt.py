"""Correction of the tilt: a row-plus-column map with one amplitude per layout.

Wells in a given row and column are shifted in a consistent, feature-specific
direction that is unrelated to what is in the well.
The tilt is estimated in plate-scaled units in three steps:

1. **Compound profiles.** The compound wells are centered on their plate (or
   their plate layout), and replicates are averaged, so that each profile is one
   compound at one position.
2. **Map.** One additive row-plus-column map per feature is fitted on the
   compound profiles of all plate layouts.
   Compounds are assumed to be placed independently of position, so their own
   effects average out and the position effect remains.
3. **Amplitude.** Each plate layout gets one amplitude, the scale at which the map
   best matches its compound profiles, shrunk toward the other layouts by
   empirical Bayes (`shrink_amplitude`).

The effect of a well is ``amplitude * map(row, column)``.
Two variants of the method are available, so that both earlier analyses can be
reproduced:

======================== ============================= ===========================
option                   pccma (default)               cardiac fibrosis screen
======================== ============================= ===========================
``map_method``           ``median_backfit``: row and   ``winsorized_least_squares``:
                         column levels by backfitting, least squares, then a refit
                         each level the median         with residuals clipped to
                                                       three robust deviations
``amplitude_method``     ``weighted_median_slope``:    ``least_squares``: one
                         the median of per-feature     slope over all features
                         slopes, weighted by map
                         energy
``replicate_grouping``   ``compound_position``:        ``layout_well``: average
                         average per compound, row     per layout and well, then
                         and column, each plate        center each layout
                         centered first
``control_effect``       ``row_only``: control wells   ``full_map``: every well
                         outside the compound columns  gets the full map
                         get the row part only
======================== ============================= ===========================
"""

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cytodxrx.correction import (
    PLATE_SCALED_UNITS,
    Correction,
    CorrectionContext,
    Evidence,
    FittedCorrection,
)
from cytodxrx.correction_registry import register_correction
from cytodxrx.decision_rules import (
    MAD_TO_STANDARD_DEVIATION,
    N_BOOTSTRAP,
    RANDOM_SEED,
    TILT_BACKFIT_ITERATIONS,
)
from cytodxrx.plate import row_label

WINSOR_ROBUST_DEVIATIONS = 3.0


@dataclass(frozen=True)
class TiltMap:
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
) -> TiltMap:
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
    TiltMap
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
    return TiltMap(row_level, column_level, np.zeros(profiles.shape[1]))


def winsorized_least_squares_map(
    profiles: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    n_rows: int,
    n_columns: int,
) -> TiltMap:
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
    TiltMap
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
    return TiltMap(row_level, column_level, (design @ coef).mean(axis=0))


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
    return float(slope[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def least_squares_slope(profiles: np.ndarray, map_values: np.ndarray) -> float:
    """Return the scale ``a`` that minimizes ``sum((profiles - a * map) ** 2)``.

    Parameters
    ----------
    profiles, map_values : numpy.ndarray
        Profiles by features, and the map at the same positions.

    Returns
    -------
    float
        ``sum(profiles * map) / sum(map ** 2)``.
    """
    return float((profiles * map_values).sum() / (map_values * map_values).sum())


def shrink_amplitude(
    amplitudes: dict[Hashable, tuple[float, float]], target: Hashable
) -> float:
    """Shrink one layout's amplitude toward the other layouts (empirical Bayes).

    Let ``a`` and ``se`` be the amplitudes and standard errors of the other layouts.
    ``tau2 = max(0, var(a) - mean(se ** 2))`` is the layout-to-layout variance left
    after sampling error, ``mean`` is the average of ``a`` weighted by
    ``1 / (se ** 2 + tau2)``, and the result is ``mean + w * (own - mean)`` with
    ``w = tau2 / (tau2 + own_se ** 2)``, between 0 and 1.
    With fewer than two other layouts the own amplitude is returned.

    Parameters
    ----------
    amplitudes : dict
        Each layout's amplitude and standard error.
    target : hashable
        The layout to shrink.

    Returns
    -------
    float
        The shrunk amplitude.
    """
    others = [value for key, value in amplitudes.items() if key != target]
    own, own_se = amplitudes[target]
    if len(others) < 2:  # noqa: PLR2004 - a variance needs two layouts
        return float(own)
    values = np.array([value[0] for value in others])
    errors = np.array([value[1] for value in others])
    tau2 = max(0.0, values.var(ddof=1) - np.mean(errors**2))
    variances = errors**2 + tau2
    if np.all(variances > 0):
        mean = np.average(values, weights=1 / variances)
    else:
        mean = float(np.mean(values[variances == 0]))
    weight = tau2 / (tau2 + own_se**2) if tau2 + own_se**2 > 0 else 0.0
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
    """

    values: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    layouts: np.ndarray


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
        ``compound_position``: center each plate, then average per compound, row
        and column (in order of first appearance).
        ``layout_well``: average per plate layout and well (sorted), then center
        each plate layout.
    compound_pattern : str, optional
        A regular expression whose first group is the part of the compound
        identifier to group by, for example the BRD identifier without its batch
        suffix, to group batches of one compound; by default the whole identifier.
        Used only with ``compound_position``.

    Returns
    -------
    CompoundProfiles
        The profiles, their zero-based rows and columns, and their layouts.
    """
    if replicate_grouping == "compound_position":
        well_values = values[wells]
        plate_centered = (
            well_values
            - pd.DataFrame(well_values)
            .groupby(context.plate[wells])
            .transform("mean")
            .to_numpy()
        )
        compound = pd.Series(context.compound[wells], dtype=object)
        if compound_pattern is not None:
            compound = compound.str.extract(compound_pattern)[0]
        keys = pd.DataFrame(
            {
                "compound": compound.to_numpy(),
                "row": context.row[wells],
                "column": context.column[wells],
            }
        )
        # one profile per compound and position, numbered in order of appearance
        # (the order matters: the bootstrap draws profiles by number)
        profile_number = (
            keys.groupby(["compound", "row", "column"], sort=False).ngroup().to_numpy()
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
        )
    if replicate_grouping == "layout_well":
        frame = pd.DataFrame(values[wells])
        frame["layout"] = context.plate_layout[wells]
        frame["well"] = context.well[wells]
        averaged = frame.groupby(["layout", "well"]).mean()
        averaged = averaged - averaged.groupby(level="layout").transform("mean")
        layout_and_well = averaged.index.to_frame(index=False)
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
        )
    msg = f"unknown replicate_grouping {replicate_grouping!r}"
    raise ValueError(msg)


@register_correction
class TiltCorrection(Correction):
    """Remove a shared row-plus-column map scaled by one amplitude per layout.

    Parameters
    ----------
    map_method : str, optional
        ``median_backfit`` or ``winsorized_least_squares``.
    amplitude_method : str, optional
        ``weighted_median_slope`` or ``least_squares``.
    replicate_grouping : str, optional
        ``compound_position`` or ``layout_well``; see `compound_profiles`.
    control_effect : str, optional
        ``row_only`` or ``full_map``.
    min_cells : int, optional
        Leave out compound wells with fewer cells than this (needs cell counts).
    compound_pattern : str, optional
        Group replicates by the part of the identifier this expression captures;
        see `compound_profiles`.
    """

    technical_artifact = "tilt"
    units = PLATE_SCALED_UNITS
    requires = ("control_column_offset", "control_interior_offset", "cell_count")

    def __init__(  # noqa: PLR0913, PLR0917 - one argument per option
        self,
        map_method: str = "median_backfit",
        amplitude_method: str = "weighted_median_slope",
        replicate_grouping: str = "compound_position",
        control_effect: str = "row_only",
        min_cells: int | None = None,
        compound_pattern: str | None = None,
    ) -> None:
        """Store the options; see the class docstring."""
        self.map_method = map_method
        self.amplitude_method = amplitude_method
        self.replicate_grouping = replicate_grouping
        self.control_effect = control_effect
        self.min_cells = min_cells
        self.compound_pattern = compound_pattern

    def _fitting_wells(self, context: CorrectionContext) -> np.ndarray:
        """Return the compound wells that the map is fitted on.

        When cell counts are given, wells without a count are left out (as pccma
        did), and with ``min_cells`` so are wells with fewer cells.
        """
        use = context.is_compound.copy()
        counted = np.isfinite(context.cell_count) & (context.cell_count > 0)
        if counted.any():
            use &= counted
        if self.min_cells is not None:
            use &= context.cell_count >= self.min_cells
        return np.where(use)[0]

    def fit_map(
        self, profiles: CompoundProfiles, context: CorrectionContext
    ) -> TiltMap:
        """Fit the map on compound profiles with the chosen method.

        Parameters
        ----------
        profiles : CompoundProfiles
            The output of `compound_profiles`.
        context : cytodxrx.correction.CorrectionContext
            The design, for the plate size.

        Returns
        -------
        TiltMap
            The map.
        """
        if self.map_method == "median_backfit":
            return backfit_median_map(
                profiles.values,
                profiles.rows,
                profiles.columns,
                context.n_rows,
                context.n_columns,
            )
        if self.map_method == "winsorized_least_squares":
            return winsorized_least_squares_map(
                profiles.values,
                profiles.rows,
                profiles.columns,
                context.n_rows,
                context.n_columns,
            )
        msg = f"unknown map_method {self.map_method!r}"
        raise ValueError(msg)

    def amplitude(self, profiles: np.ndarray, map_values: np.ndarray) -> float:
        """Return the amplitude of a map in profiles with the chosen method.

        Parameters
        ----------
        profiles, map_values : numpy.ndarray
            Profiles by features, and the map at the same positions.

        Returns
        -------
        float
            The amplitude.
        """
        if self.amplitude_method == "weighted_median_slope":
            return weighted_median_slope(profiles, map_values)
        if self.amplitude_method == "least_squares":
            return least_squares_slope(profiles, map_values)
        msg = f"unknown amplitude_method {self.amplitude_method!r}"
        raise ValueError(msg)

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        """Test whether a map learned on other layouts predicts a held-out layout.

        See `cytodxrx.held_out_position.held_out_map_test`.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in plate-scaled units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well.

        Returns
        -------
        cytodxrx.correction.Evidence
            The permutation test, or untested with fewer than two layouts.
        """
        from cytodxrx.held_out_position import held_out_map_test  # noqa: PLC0415

        wells = self._fitting_wells(context)
        if len(wells) == 0:
            return Evidence.untested("no compound wells")
        profiles = compound_profiles(values, context, wells, "compound_position")
        return held_out_map_test(profiles, context.n_rows, context.n_columns)

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        """Fit the map and the amplitude of every layout.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in plate-scaled units, after the cell-count
            correction when it is used.
        context : cytodxrx.correction.CorrectionContext
            The design of every well.

        Returns
        -------
        cytodxrx.correction.FittedCorrection
            The shift ``-amplitude * map`` in plate-scaled units, and the tables
            ``amplitudes`` and ``map``.

        Raises
        ------
        ValueError
            Without compound wells.
        """
        wells = self._fitting_wells(context)
        if len(wells) == 0:
            msg = "no compound wells to fit the tilt on"
            raise ValueError(msg)
        profiles = compound_profiles(
            values, context, wells, self.replicate_grouping, self.compound_pattern
        )
        tilt_map = self.fit_map(profiles, context)

        # one amplitude per layout, with a bootstrap standard error; the layouts
        # are visited in a fixed order because they share one random generator
        rng = np.random.default_rng(RANDOM_SEED)
        raw_amplitudes: dict[Hashable, tuple[float, float, int]] = {}
        layout_order = (
            sorted(set(profiles.layouts))
            if self.replicate_grouping == "layout_well"
            else list(dict.fromkeys(context.plate_layout))
        )
        for layout in layout_order:
            layout_wells = wells[context.plate_layout[wells] == layout]
            if len(layout_wells) == 0:
                continue
            if self.replicate_grouping == "layout_well":
                in_layout = profiles.layouts == layout
                layout_profiles = CompoundProfiles(
                    profiles.values[in_layout],
                    profiles.rows[in_layout],
                    profiles.columns[in_layout],
                    profiles.layouts[in_layout],
                )
            else:
                layout_profiles = compound_profiles(
                    values,
                    context,
                    layout_wells,
                    self.replicate_grouping,
                    self.compound_pattern,
                )
            map_values = tilt_map.at(layout_profiles.rows, layout_profiles.columns)
            if not (map_values * map_values).sum() > 0:
                continue  # the map is 0 at every position of this layout
            n_profiles = len(layout_profiles.values)
            bootstrap_amplitudes = [
                self.amplitude(layout_profiles.values[draw], map_values[draw])
                for draw in (
                    rng.integers(0, n_profiles, n_profiles) for _ in range(N_BOOTSTRAP)
                )
            ]
            raw_amplitudes[layout] = (
                self.amplitude(layout_profiles.values, map_values),
                float(np.std(bootstrap_amplitudes)),
                n_profiles,
            )

        amplitude_and_error = {
            layout: (amplitude, error)
            for layout, (amplitude, error, _) in raw_amplitudes.items()
        }
        shrunk = {
            layout: shrink_amplitude(amplitude_and_error, layout)
            for layout in raw_amplitudes
        }

        # the effect of every well in use: the shrunk amplitude of its layout times
        # the map; a layout without an amplitude is not corrected
        compound_columns = np.array(context.compound_columns) - 1
        effect = np.zeros_like(values)
        in_use = context.role != "empty"
        for layout in dict.fromkeys(context.plate_layout):
            amplitude = shrunk.get(layout, 0.0)
            in_layout = (context.plate_layout == layout) & in_use
            rows = context.row[in_layout]
            columns = context.column[in_layout] - 1
            map_at_wells = tilt_map.at(rows, columns)
            if self.control_effect == "row_only":
                # wells outside the compound columns (the control columns) get the
                # row part only: no compound sits there, so their column level
                # was not estimated
                outside = ~np.isin(columns, compound_columns)
                row_part = tilt_map.row_level[rows] - tilt_map.center
                map_at_wells[outside] = row_part[outside]
            effect[in_layout] = amplitude * map_at_wells

        amplitudes = pd.DataFrame(
            [
                {
                    "Metadata_Plate_Layout": layout,
                    "compound_profiles": raw_amplitudes[layout][2]
                    if layout in raw_amplitudes
                    else 0,
                    "raw_amplitude": raw_amplitudes[layout][0]
                    if layout in raw_amplitudes
                    else np.nan,
                    "standard_error": raw_amplitudes[layout][1]
                    if layout in raw_amplitudes
                    else np.nan,
                    "amplitude": shrunk.get(layout, 0.0),
                }
                for layout in dict.fromkeys(context.plate_layout)
            ]
        )
        map_table = pd.DataFrame(
            {
                "position": [f"row {row_label(k)}" for k in range(context.n_rows)]
                + [f"column {k + 1}" for k in range(context.n_columns)],
                "size": np.sqrt(
                    np.mean(
                        np.vstack([tilt_map.row_level, tilt_map.column_level]) ** 2,
                        axis=1,
                    )
                ),
            }
        )
        return FittedCorrection(
            -effect,
            np.ones(values.shape[1], dtype=bool),
            parameters={"amplitudes": amplitudes, "map": map_table},
            notes=[
                f"tilt fitted on {len(wells)} compound wells "
                f"in {len(raw_amplitudes)} plate layouts"
            ],
        )
