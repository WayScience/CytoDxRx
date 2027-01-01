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
   empirical Bayes (`cytodxrx.position_map.shrink_amplitude`).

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

import dataclasses
from collections.abc import Hashable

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
from cytodxrx.decision_rules import N_BOOTSTRAP, RANDOM_SEED
from cytodxrx.held_out_position import held_out_map_test
from cytodxrx.plate import row_label
from cytodxrx.position_map import (
    CompoundProfiles,
    RowColumnMap,
    backfit_median_map,
    compound_profiles,
    least_squares_slope,
    shrink_amplitude,
    weighted_median_slope,
    winsorized_least_squares_map,
)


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
        ``compound_position`` or ``layout_well``; see
        `cytodxrx.position_map.compound_profiles`.
    control_effect : str, optional
        ``row_only`` or ``full_map``.
    min_cells : int, optional
        Leave out compound wells with fewer cells than this (needs cell counts).
    compound_pattern : str, optional
        Group replicates by the part of the identifier this expression captures;
        see `cytodxrx.position_map.compound_profiles`. Detection uses it too:
        compounds whose identifiers share that part count as one compound when
        the held-out layout's compounds are left out of its training profiles.
        Without it, compounds are matched by their exact identifiers.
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
        """Store and validate the options; see the class docstring."""
        valid_options = {
            "map_method": ("median_backfit", "winsorized_least_squares"),
            "amplitude_method": ("weighted_median_slope", "least_squares"),
            "replicate_grouping": ("compound_position", "layout_well"),
            "control_effect": ("row_only", "full_map"),
        }
        given = {
            "map_method": map_method,
            "amplitude_method": amplitude_method,
            "replicate_grouping": replicate_grouping,
            "control_effect": control_effect,
        }
        for name, value in given.items():
            if value not in valid_options[name]:
                msg = (
                    f"{name} must be one of {list(valid_options[name])}, got {value!r}"
                )
                raise ValueError(msg)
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
    ) -> RowColumnMap:
        """Fit the map on compound profiles with the chosen method.

        Parameters
        ----------
        profiles : CompoundProfiles
            The output of `compound_profiles`.
        context : cytodxrx.correction.CorrectionContext
            The design, for the plate size.

        Returns
        -------
        RowColumnMap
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
        wells = self._fitting_wells(context)
        if len(wells) == 0:
            return Evidence.untested("no compound wells")
        # one profile per layout and well, so that no profile mixes wells of two
        # layouts and a held-out layout stays out of its own prediction
        profiles = compound_profiles(values, context, wells, "layout_well")
        if self.compound_pattern is not None:
            # batches of one compound count as one compound when the held-out
            # layout's compounds are left out of its training profiles
            identifiers = pd.Series(profiles.compounds, dtype=object)
            grouped = identifiers.str.extract(self.compound_pattern)[0]
            profiles = dataclasses.replace(
                profiles, compounds=grouped.fillna(identifiers).to_numpy()
            )
        return held_out_map_test(profiles, context.n_rows, context.n_columns)

    def _amplitude_map(
        self,
        values: np.ndarray,
        wells: np.ndarray,
        layout: Hashable,
        tilt_map: RowColumnMap,
        context: CorrectionContext,
    ) -> tuple[RowColumnMap, bool]:
        """Return the leave-one-layout-out map for ``layout``, or ``tilt_map``.

        Excludes held-out layout wells before averaging compound profiles so no
        values from ``layout`` can leak into the training map.
        """
        other_wells = wells[context.plate_layout[wells] != layout]
        if len(other_wells) == 0:
            return tilt_map, True
        other_profiles = compound_profiles(
            values,
            context,
            other_wells,
            self.replicate_grouping,
            self.compound_pattern,
        )
        return self.fit_map(other_profiles, context), False

    @staticmethod
    def _scale_to_final(
        amp_map: RowColumnMap,
        tilt_map: RowColumnMap,
        layout_profiles: CompoundProfiles,
    ) -> float | None:
        """Return ``<amp_map, tilt_map> / <tilt_map, tilt_map>``, or None if 0."""
        map_values = amp_map.at(layout_profiles.rows, layout_profiles.columns)
        final_values = tilt_map.at(layout_profiles.rows, layout_profiles.columns)
        final_energy = float((final_values * final_values).sum())
        if not final_energy > 0:
            return None
        return float((map_values * final_values).sum()) / final_energy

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

        # one amplitude per layout, with a bootstrap standard error; when at
        # least two layouts are present, each layout's amplitude is fitted
        # against the leave-one-layout-out map to avoid in-sample optimism bias
        rng = np.random.default_rng(RANDOM_SEED)
        raw_amplitudes: dict[Hashable, tuple[float, float, int]] = {}
        layout_order = (
            sorted(set(profiles.layouts))
            if self.replicate_grouping == "layout_well"
            else list(dict.fromkeys(context.plate_layout))
        )
        single_layout_in_sample = False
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
            amp_map, in_sample = self._amplitude_map(
                values, wells, layout, tilt_map, context
            )
            single_layout_in_sample |= in_sample
            map_values = amp_map.at(layout_profiles.rows, layout_profiles.columns)
            if not (map_values * map_values).sum() > 0:
                continue  # the map is 0 at every position of this layout
            # Convert the LOO-map amplitude and SE into the shared tilt_map's
            # scale; skip layouts where the shared map has zero energy.
            scale_to_final = self._scale_to_final(amp_map, tilt_map, layout_profiles)
            if scale_to_final is None:
                continue
            n_profiles = len(layout_profiles.values)
            # a resample that lands only where the map is 0 carries no amplitude
            # and is left out of the standard error
            draws = (
                rng.integers(0, n_profiles, n_profiles) for _ in range(N_BOOTSTRAP)
            )
            bootstrap_amplitudes = [
                self.amplitude(layout_profiles.values[draw], map_values[draw])
                * scale_to_final
                for draw in draws
                if (map_values[draw] * map_values[draw]).sum() > 0
            ]
            raw_amplitudes[layout] = (
                self.amplitude(layout_profiles.values, map_values) * scale_to_final,
                float(np.std(bootstrap_amplitudes, ddof=1))
                if len(bootstrap_amplitudes) > 1
                else 0.0,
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
                # centered row part only: row_level is separately centered around 0
                # so no column offset leaks into control columns
                outside = ~np.isin(columns, compound_columns)
                map_at_wells[outside] = tilt_map.row_level[rows][outside]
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
        notes = [
            f"tilt fitted on {len(wells)} compound wells "
            f"in {len(raw_amplitudes)} plate layouts"
        ]
        if single_layout_in_sample:
            notes.append(
                "single plate layout: amplitude was fitted in-sample without a "
                "held-out layout"
            )
        return FittedCorrection(
            -effect,
            np.ones(values.shape[1], dtype=bool),
            parameters={"amplitudes": amplitudes, "map": map_table},
            notes=notes,
        )
