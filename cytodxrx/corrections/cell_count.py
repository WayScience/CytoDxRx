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


def _clipped_to_plate_quantiles(
    covariate: np.ndarray, plates: np.ndarray
) -> np.ndarray:
    """Clip a covariate to the 5th and 95th percentiles of its plate.

    A few nearly empty or overgrown wells would otherwise be extrapolated far
    beyond the counts the slope was fitted on.
    """
    low, high = CELL_COUNT_WINSOR_QUANTILES
    quantiles = pd.Series(covariate).groupby(plates).quantile([low, high]).unstack()
    lower = pd.Series(plates).map(quantiles[low]).to_numpy()
    upper = pd.Series(plates).map(quantiles[high]).to_numpy()
    return np.clip(covariate, lower, upper)


def _control_covariate(
    context: CorrectionContext, log_count: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the counted control wells and their centered log count.

    The log count is centered within plate and column, and not clipped, so that
    only count differences between control wells of one plate and column, which
    hold the same substance, inform the slope.
    """
    counted_controls = np.where(context.is_control & np.isfinite(log_count))[0]
    plate_and_column = [
        context.plate[counted_controls],
        context.column[counted_controls],
    ]
    centered_log_count = (
        log_count[counted_controls]
        - pd.Series(log_count[counted_controls])
        .groupby(plate_and_column)
        .transform("mean")
        .to_numpy()
    )
    return counted_controls, centered_log_count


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
        counted_controls, centered_log_count = _control_covariate(context, log_count)
        if len(counted_controls) < MIN_CONTROL_WELLS_PER_PLATE or not np.any(
            centered_log_count != 0
        ):
            return Evidence.untested("no cell counts of control wells to compare with")
        plate_and_column = [
            context.plate[counted_controls],
            context.column[counted_controls],
        ]
        centered_features = _centered_within(values[counted_controls], plate_and_column)
        feature_energy = (centered_features**2).sum(axis=0)
        varies = feature_energy > 0
        centered_features = centered_features[:, varies]
        feature_energy = feature_energy[varies]
        count_energy = (centered_log_count**2).sum()

        def mean_squared_correlation(log_counts: np.ndarray) -> float:
            """Average over features of the squared correlation with the counts."""
            covariance = log_counts @ centered_features
            return float(np.mean(covariance**2 / (count_energy * feature_energy)))

        plate_column_groups = list(
            pd.DataFrame({"plate": plate_and_column[0], "column": plate_and_column[1]})
            .groupby(["plate", "column"])
            .indices.values()
        )
        rng = np.random.default_rng(RANDOM_SEED)
        null = np.empty(N_PERMUTATIONS)
        for draw in range(N_PERMUTATIONS):
            # shuffling within plate and column keeps each group's centered counts
            shuffled = centered_log_count.copy()
            for members in plate_column_groups:
                shuffled[members] = centered_log_count[rng.permutation(members)]
            null[draw] = mean_squared_correlation(shuffled)
        return permutation_evidence(
            mean_squared_correlation(centered_log_count),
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
            The shift ``-slope * covariate`` in plate-scaled units, and a table of
            the slopes.

        Raises
        ------
        ValueError
            Without cell counts for at least three control wells.
        """
        log_count = log_cell_count(context)
        counted_controls, centered_log_count = _control_covariate(context, log_count)
        if len(counted_controls) < MIN_CONTROL_WELLS_PER_PLATE:
            msg = "fewer than three control wells have a cell count"
            raise ValueError(msg)
        plate_and_column = [
            context.plate[counted_controls],
            context.column[counted_controls],
        ]
        centered_features = _centered_within(values[counted_controls], plate_and_column)
        # least-squares slope through the origin, one per feature
        slope = (centered_log_count[:, None] * centered_features).sum(axis=0) / (
            centered_log_count**2
        ).sum()

        # the covariate of each well: compound wells against their plate's compound
        # wells, control wells within plate and column; both clipped per plate
        covariate = np.zeros(context.n_wells)
        counted_compounds = np.where(context.is_compound & np.isfinite(log_count))[0]
        if len(counted_compounds):
            plates = context.plate[counted_compounds]
            plate_centered = (
                log_count[counted_compounds]
                - pd.Series(log_count[counted_compounds])
                .groupby(plates)
                .transform("mean")
                .to_numpy()
            )
            covariate[counted_compounds] = _clipped_to_plate_quantiles(
                plate_centered, plates
            )
        covariate[counted_controls] = _clipped_to_plate_quantiles(
            centered_log_count, context.plate[counted_controls]
        )
        shift = -np.outer(covariate, slope)
        in_use = context.is_compound | context.is_control
        uncounted = int((in_use & ~np.isfinite(log_count)).sum())
        notes = []
        if uncounted:
            notes.append(f"{uncounted} wells have no cell count and are not corrected")
        return FittedCorrection(
            shift,
            np.ones(values.shape[1], dtype=bool),
            parameters={"slopes": pd.DataFrame({"slope": slope})},
            notes=notes,
        )
