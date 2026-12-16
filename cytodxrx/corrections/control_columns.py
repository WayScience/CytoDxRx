"""Corrections of the control columns.

**Control-column offset** (``control_column_offset``).
On many plates the control wells of one control column differ from those of
another by a plate-specific offset, although they hold the same substance.
Within each plate, control, kind of cells and feature, the control wells of each
control column are mapped, keeping their ranks, onto the pooled distribution of
the plate's wells of that control and kind in all control columns.
Only columns that hold controls and no compounds take part. Matching within one
kind of cells keeps the difference between kinds, which is biology: pooling a
column of mostly healthy cells with one of mostly failing cells would pull both
toward the mixture. Two controls (such as DMSO and a positive control) are kept
apart the same way.

**Control-to-interior offset** (``control_interior_offset``).
The columns outside the compound columns (usually the control columns at the
edges) can differ from the interior of the plate.
Within each plate layout, the wells of such a column are mapped, keeping their
ranks, onto a reference from the interior:

- ``reference="controls"`` (the default): the same control on the same kind of
  cells, in the compound columns. The same biology sits in both places, so the
  difference is technical; this is the comparison that makes the correction
  identifiable by design.
- ``reference="compounds"``: the layout's compound wells, as the pccma
  neuroblastoma pipeline did. This assumes that most compounds have no effect,
  so the compound wells stand in for controls; a design grade does not cover it.

The two are the steps E3a and E3 of the pccma pipeline. They work in original
units.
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
        # blocks of one plate, control and kind of cells: shuffling columns within
        # them keeps a difference between controls or kinds from looking like a
        # column difference
        return between_group_share_test(
            standardized,
            context.column[wells],
            context.within_kind(context.plate, context.compound)[wells],
            "share of the within-plate variance of the control wells of one control "
            "and kind of cells that lies between control columns",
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
            With fewer than two control columns, or a plate on which no control
            on one kind of cells sits in two control columns.
        """
        columns = context.control_only_columns
        if len(columns) < MIN_WELLS_PER_GROUP:
            msg = "fewer than two columns hold only controls"
            raise ValueError(msg)
        wells = _control_wells_in_control_columns(context)
        shift = np.zeros_like(values)
        unmatched: dict[str, int] = {}
        for plate in dict.fromkeys(context.plate[wells]):
            on_plate = wells & (context.plate == plate)
            matched_any = False
            # the same control on the same kind of cells: two controls (such as
            # DMSO and a positive control) or two kinds are never pooled
            biology = context.within_kind(context.compound)
            for label in dict.fromkeys(biology[on_plate]):
                of_kind = on_plate & (biology == label)
                groups = [
                    group
                    for group in (
                        np.where(of_kind & (context.column == c))[0] for c in columns
                    )
                    if len(group)
                ]
                if len(groups) < MIN_WELLS_PER_GROUP:
                    # this control and kind sit in one control column only:
                    # nothing to compare them with, so they are left as they are
                    unmatched[str(plate)] = unmatched.get(str(plate), 0) + int(
                        of_kind.sum()
                    )
                    continue
                matched_any = True
                pooled = np.sort(np.vstack([values[g] for g in groups]), axis=0)
                for group in groups:
                    shift[group] = (
                        match_to_reference(values[group], pooled) - values[group]
                    )
            if not matched_any:
                msg = (
                    f"plate {plate}: no control on one kind of cells sits in two "
                    "control columns"
                )
                raise ValueError(msg)
        notes = [
            f"plate {plate}: {count} control wells whose control and kind of cells "
            "sit in one control column only were left as they are"
            for plate, count in unmatched.items()
        ]
        return FittedCorrection(
            shift, np.ones(values.shape[1], dtype=bool), notes=notes
        )


_REFERENCES = ("controls", "compounds")


def _outer_wells(context: CorrectionContext) -> np.ndarray:
    """Wells in use in a column that holds no compound on any plate."""
    in_use = context.role != "empty"
    return in_use & ~np.isin(context.column, context.compound_columns)


@register_correction
class ControlInteriorMatching(Correction):
    """Match the columns outside the compound columns to the interior."""

    technical_artifact = "control_interior_offset"
    requires = ("control_column_offset",)

    def __init__(self, reference: str = "controls") -> None:
        """Choose the interior reference of the outer columns.

        Parameters
        ----------
        reference : str, optional
            ``controls`` (default): the same control on the same kind of cells
            in the compound columns. ``compounds``: the layout's compound wells,
            as the pccma pipeline did; this assumes most compounds have no
            effect.

        Raises
        ------
        ValueError
            For another reference.
        """
        if reference not in _REFERENCES:
            msg = f"reference must be one of {_REFERENCES}, got {reference!r}"
            raise ValueError(msg)
        self.reference = reference

    def _pairs(self, context: CorrectionContext) -> list[tuple[np.ndarray, np.ndarray]]:
        """Pair each group of outer wells with its interior reference wells.

        With ``controls``, a group is the outer wells of one plate layout, column,
        control and kind of cells, and its reference the wells of the same
        control and kind in the layout's compound columns. With ``compounds``, a
        group is an outer column of a layout, and its reference the layout's
        compound wells. Groups without reference wells are left out.
        """
        outer = _outer_wells(context)
        if self.reference == "compounds":
            interior = context.is_compound
            identity = np.full(context.n_wells, "", dtype=object)
        else:
            interior = context.is_control & np.isin(
                context.column, context.compound_columns
            )
            identity = context.within_kind(context.compound)
        pairs = []
        for layout in dict.fromkeys(context.plate_layout[outer]):
            in_layout = context.plate_layout == layout
            for column in sorted(set(context.column[outer & in_layout])):
                in_column = outer & in_layout & (context.column == column)
                for label in dict.fromkeys(identity[in_column]):
                    rows = np.where(in_column & (identity == label))[0]
                    reference = np.where(interior & in_layout & (identity == label))[0]
                    if len(reference):
                        pairs.append((rows, reference))
        return pairs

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
        pairs = self._pairs(context)
        if not pairs:
            return Evidence.untested(
                "no outer wells with interior reference wells of the same biology"
            )
        outer_rows = np.concatenate([rows for rows, _ in pairs])
        reference_rows = np.unique(np.concatenate([ref for _, ref in pairs]))
        wells = np.concatenate([outer_rows, reference_rows])
        is_outer = np.r_[
            np.ones(len(outer_rows), bool), np.zeros(len(reference_rows), bool)
        ]
        block = (
            context.within_kind(context.plate_layout, context.compound)
            if self.reference == "controls"
            else context.plate_layout.astype(str)
        )
        scale = values[wells].std(axis=0)
        usable = scale > 0
        standardized = values[np.ix_(wells, usable)] / scale[usable]
        return between_group_share_test(
            standardized,
            is_outer,
            block[wells],
            f"share of the within-layout variance that lies between the outer "
            f"columns and their interior reference ({self.reference})",
        )

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        """Map the outer columns onto their interior reference, layout by layout.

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
            When no outer well has an interior reference (with ``controls``: no
            control wells among the compounds of the same control and kind), or a
            group has fewer than two outer or reference wells.
        """
        pairs = self._pairs(context)
        if not pairs:
            what = (
                "no control wells among the compounds hold the outer columns' "
                "controls on the same kind of cells"
                if self.reference == "controls"
                else "no compound wells to match the outer columns to"
            )
            raise ValueError(what)
        shift = np.zeros_like(values)
        for rows, reference in pairs:
            if min(len(rows), len(reference)) < MIN_WELLS_PER_GROUP:
                msg = (
                    f"{len(rows)} outer and {len(reference)} reference wells; need "
                    f"at least {MIN_WELLS_PER_GROUP} of each"
                )
                raise ValueError(msg)
            shift[rows] = (
                match_to_reference(values[rows], np.sort(values[reference], axis=0))
                - values[rows]
            )
        n_left = int(_outer_wells(context).sum()) - sum(len(rows) for rows, _ in pairs)
        notes = (
            [
                f"{n_left} outer wells have no interior reference and were left "
                "as they are"
            ]
            if n_left
            else []
        )
        return FittedCorrection(
            shift, np.ones(values.shape[1], dtype=bool), notes=notes
        )
