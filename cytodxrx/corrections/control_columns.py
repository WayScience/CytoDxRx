"""Corrections of the control columns.

**Control-column offset** (``control_column_offset``).
On many plates the control wells of one control column differ from those of
another by a plate-specific offset, although they hold the same substance.
Within each plate and feature, the control wells of each control column are
mapped, keeping their ranks, onto the pooled distribution of the plate's control
wells in all control columns.
Only columns that hold controls and no compounds take part.

**Control-to-interior offset** (``control_interior_offset``).
The columns outside the compound columns (usually the control columns at the
edges) can differ from the interior of the plate.
Within each plate layout and feature, every well of such a column is mapped,
keeping its rank, onto the distribution of the layout's compound wells.
This assumes that most compounds have no effect, so the compound wells stand in
for controls.

Both are the steps E3a and E3 of the pccma neuroblastoma pipeline.
They work in original units.
"""

import numpy as np

from cytodxrx.correction import (
    Correction,
    CorrectionContext,
    Evidence,
    FittedCorrection,
)
from cytodxrx.correction_registry import register_correction
from cytodxrx.corrections.quantile_matching import match_to_reference
from cytodxrx.decision_rules import MIN_WELLS_PER_GROUP
from cytodxrx.permutation_tests import between_group_share_test


def _control_wells_in_control_columns(context: CorrectionContext) -> np.ndarray:
    """Whether each well is a control well in a column without compounds."""
    return context.is_control & np.isin(context.column, context.control_only_columns)


@register_correction
class ControlColumnAlignment(Correction):
    """Line up the control columns of each plate."""

    technical_artifact = "control_column_offset"

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        """Test whether the control columns of a plate differ.

        The statistic is the share of the within-plate variance of the control
        wells that lies between their columns, averaged over features; columns
        are shuffled among the control wells of each plate.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in original units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well.

        Returns
        -------
        cytodxrx.correction.Evidence
            The permutation test, or untested with fewer than two control columns.
        """
        if len(context.control_only_columns) < MIN_WELLS_PER_GROUP:
            return Evidence.untested("fewer than two columns hold only controls")
        wells = _control_wells_in_control_columns(context)
        scale = values[wells].std(axis=0)
        usable = scale > 0
        standardized = values[np.ix_(wells, usable)] / scale[usable]
        return between_group_share_test(
            standardized,
            context.column[wells],
            context.plate[wells],
            "share of the within-plate variance of the control wells that lies "
            "between control columns",
        )

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        """Map the controls of each control column onto the plate's pooled controls.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in original units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well.

        Returns
        -------
        cytodxrx.correction.FittedCorrection
            The shift of the control wells in control columns; 0 elsewhere.

        Raises
        ------
        ValueError
            With fewer than two control columns, or a plate with fewer than two
            control wells in one of them.
        """
        columns = context.control_only_columns
        if len(columns) < MIN_WELLS_PER_GROUP:
            msg = "fewer than two columns hold only controls"
            raise ValueError(msg)
        wells = _control_wells_in_control_columns(context)
        shift = np.zeros_like(values)
        for plate in dict.fromkeys(context.plate[wells]):
            on_plate = wells & (context.plate == plate)
            groups = [np.where(on_plate & (context.column == c))[0] for c in columns]
            sizes = [len(group) for group in groups]
            if min(sizes) < MIN_WELLS_PER_GROUP:
                msg = (
                    f"plate {plate}: {sizes} control wells in columns {list(columns)}; "
                    f"need at least {MIN_WELLS_PER_GROUP} in each"
                )
                raise ValueError(msg)
            pooled_sorted = np.sort(np.vstack([values[g] for g in groups]), axis=0)
            for group in groups:
                shift[group] = (
                    match_to_reference(values[group], pooled_sorted) - values[group]
                )
        return FittedCorrection(shift, np.ones(values.shape[1], dtype=bool))


def _outer_wells(context: CorrectionContext) -> np.ndarray:
    """Wells in use in a column that holds no compound on any plate."""
    in_use = context.role != "empty"
    return in_use & ~np.isin(context.column, context.compound_columns)


@register_correction
class ControlInteriorMatching(Correction):
    """Match the columns outside the compound columns to the interior."""

    technical_artifact = "control_interior_offset"
    requires = ("control_column_offset",)

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        """Test whether the outer columns differ from the interior compound wells.

        The statistic is the share of the within-layout variance that lies
        between the outer wells and the interior compound wells, averaged over
        features; the two labels are shuffled within each plate layout.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in original units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well.

        Returns
        -------
        cytodxrx.correction.Evidence
            The permutation test, or untested without outer or compound wells.
        """
        outer = _outer_wells(context)
        interior = context.is_compound
        if not outer.any() or not interior.any():
            return Evidence.untested("no outer wells or no compound wells")
        wells = outer | interior
        scale = values[wells].std(axis=0)
        usable = scale > 0
        standardized = values[np.ix_(wells, usable)] / scale[usable]
        return between_group_share_test(
            standardized,
            outer[wells],
            context.plate_layout[wells],
            "share of the within-layout variance that lies between the outer "
            "columns and the interior compound wells",
        )

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        """Map every outer column onto its layout's compound wells.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in original units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well.

        Returns
        -------
        cytodxrx.correction.FittedCorrection
            The shift of the wells in outer columns; 0 elsewhere.

        Raises
        ------
        ValueError
            Without compound wells, or when a layout has fewer than two compound
            wells or an outer column with a single well.
        """
        outer = _outer_wells(context)
        if not context.is_compound.any():
            msg = "no compound wells to match the outer columns to"
            raise ValueError(msg)
        shift = np.zeros_like(values)
        for layout in dict.fromkeys(context.plate_layout):
            in_layout = context.plate_layout == layout
            baseline = in_layout & context.is_compound
            if baseline.sum() < MIN_WELLS_PER_GROUP:
                msg = f"plate layout {layout}: {int(baseline.sum())} compound wells"
                raise ValueError(msg)
            baseline_sorted = np.sort(values[baseline], axis=0)
            for column in sorted(set(context.column[outer & in_layout])):
                rows = np.where(outer & in_layout & (context.column == column))[0]
                if len(rows) < MIN_WELLS_PER_GROUP:
                    msg = f"plate layout {layout}: one well in outer column {column}"
                    raise ValueError(msg)
                shift[rows] = (
                    match_to_reference(values[rows], baseline_sorted) - values[rows]
                )
        return FittedCorrection(shift, np.ones(values.shape[1], dtype=bool))
