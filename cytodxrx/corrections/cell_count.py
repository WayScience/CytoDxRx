"""Correction of the number of cells in a well (``cell_count``).

The number of cells in a well, a proxy for confluence, shifts many features.
Control wells hold the same substance, so variation that follows their cell count
inside a plate and column is technical.
One slope per feature is fitted on that variation, in plate-scaled units:

``slope = sum(z * y) / sum(z ** 2)``

where ``z`` is the log cell count and ``y`` the feature of a control well, both
centered within plate and column.

The effect subtracted from a well is ``slope * z``, where for a compound well
``z`` is its log count centered on the plate's compound wells, and for a control
well its log count centered within plate and column.
Both are clipped to the 5th and 95th percentiles of their plate, so that a few
nearly empty or overgrown wells are not extrapolated.
Wells without a cell count are not corrected.

This is the cell-count part of step 7 of the pccma neuroblastoma pipeline.
"""

import numpy as np
import pandas as pd

from cytodxrx.correction import (
    PLATE_SCALED_UNITS,
    Correction,
    CorrectionContext,
    Evidence,
    FittedCorrection,
    permutation_evidence,
)
from cytodxrx.correction_registry import register_correction
from cytodxrx.decision_rules import (
    CELL_COUNT_WINSOR_QUANTILES,
    MIN_CONTROL_WELLS_PER_PLATE,
    N_PERMUTATIONS,
    RANDOM_SEED,
)


def log_cell_count(context: CorrectionContext) -> np.ndarray:
    """Return the natural log of the cell count; NaN where it is missing or 0.

    Parameters
    ----------
    context : cytodxrx.correction.CorrectionContext
        The design of every well, with its cell count.

    Returns
    -------
    numpy.ndarray
        One value per well.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(context.cell_count > 0, context.cell_count, np.nan))


def _centered_within(values: np.ndarray, keys: list[np.ndarray]) -> np.ndarray:
    """Subtract the mean of each group (given by keys) from values."""
    frame = pd.DataFrame(values)
    return values - frame.groupby(keys).transform("mean").to_numpy()


def _clipped_to_plate_quantiles(z: np.ndarray, plates: np.ndarray) -> np.ndarray:
    """Clip a covariate to its plate's winsorizing quantiles."""
    low, high = CELL_COUNT_WINSOR_QUANTILES
    quantiles = pd.Series(z).groupby(plates).quantile([low, high]).unstack()
    lower = pd.Series(plates).map(quantiles[low]).to_numpy()
    upper = pd.Series(plates).map(quantiles[high]).to_numpy()
    return np.clip(z, lower, upper)


def _control_covariate(
    context: CorrectionContext, log_count: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the counted control wells and their centered log count.

    The log count is centered within plate and column, and not clipped.
    """
    wells = np.where(context.is_control & np.isfinite(log_count))[0]
    keys = [context.plate[wells], context.column[wells]]
    centered = (
        log_count[wells]
        - pd.Series(log_count[wells]).groupby(keys).transform("mean").to_numpy()
    )
    return wells, centered


@register_correction
class CellCountAdjustment(Correction):
    """Remove one slope per feature against the log cell count."""

    technical_artifact = "cell_count"
    units = PLATE_SCALED_UNITS
    requires = ("control_column_offset", "control_interior_offset")

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        """Test whether features follow the cell count of the control wells.

        The statistic is the squared correlation between the centered log count
        and each centered feature of the control wells, averaged over features;
        counts are shuffled within plate and column.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in plate-scaled units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well, with its cell count.

        Returns
        -------
        cytodxrx.correction.Evidence
            The permutation test, or untested without enough counted controls.
        """
        log_count = log_cell_count(context)
        wells, z = _control_covariate(context, log_count)
        if len(wells) < MIN_CONTROL_WELLS_PER_PLATE or not np.any(z != 0):
            return Evidence.untested("no cell counts of control wells to compare with")
        keys = [context.plate[wells], context.column[wells]]
        y = _centered_within(values[wells], keys)
        y_energy = (y**2).sum(axis=0)
        usable = y_energy > 0
        y, y_energy = y[:, usable], y_energy[usable]
        z_energy = (z**2).sum()

        def mean_r2(covariate: np.ndarray) -> float:
            return float(np.mean((covariate @ y) ** 2 / (z_energy * y_energy)))

        groups = list(
            pd.DataFrame({"p": keys[0], "c": keys[1]})
            .groupby(["p", "c"])
            .indices.values()
        )
        rng = np.random.default_rng(RANDOM_SEED)
        null = np.empty(N_PERMUTATIONS)
        for draw in range(N_PERMUTATIONS):
            shuffled = z.copy()
            for index in groups:
                shuffled[index] = z[rng.permutation(index)]
            null[draw] = mean_r2(shuffled)
        return permutation_evidence(
            mean_r2(z),
            null,
            "squared correlation between the log cell count and the features of "
            "control wells, within plate and column",
        )

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        """Fit one slope per feature and the effect of every counted well.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in plate-scaled units.
        context : cytodxrx.correction.CorrectionContext
            The design of every well, with its cell count.

        Returns
        -------
        cytodxrx.correction.FittedCorrection
            The shift ``-slope * z`` in plate-scaled units, and a table of the
            slopes.

        Raises
        ------
        ValueError
            Without cell counts for at least three control wells.
        """
        log_count = log_cell_count(context)
        control_wells, z_control_raw = _control_covariate(context, log_count)
        if len(control_wells) < MIN_CONTROL_WELLS_PER_PLATE:
            msg = "fewer than three control wells have a cell count"
            raise ValueError(msg)
        keys = [context.plate[control_wells], context.column[control_wells]]
        y = _centered_within(values[control_wells], keys)
        slope = (z_control_raw[:, None] * y).sum(axis=0) / (z_control_raw**2).sum()

        z = np.zeros(context.n_wells)
        compound_wells = np.where(context.is_compound & np.isfinite(log_count))[0]
        if len(compound_wells):
            plates = context.plate[compound_wells]
            centered = (
                log_count[compound_wells]
                - pd.Series(log_count[compound_wells])
                .groupby(plates)
                .transform("mean")
                .to_numpy()
            )
            z[compound_wells] = _clipped_to_plate_quantiles(centered, plates)
        z[control_wells] = _clipped_to_plate_quantiles(
            z_control_raw, context.plate[control_wells]
        )
        shift = -np.outer(z, slope)
        counted = np.isfinite(log_count) & (context.is_compound | context.is_control)
        notes = []
        uncounted = int(((context.is_compound | context.is_control) & ~counted).sum())
        if uncounted:
            notes.append(f"{uncounted} wells have no cell count and are not corrected")
        return FittedCorrection(
            shift,
            np.ones(values.shape[1], dtype=bool),
            parameters={"slopes": pd.DataFrame({"slope": slope})},
            notes=notes,
        )
