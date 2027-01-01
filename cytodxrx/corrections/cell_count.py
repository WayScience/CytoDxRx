"""Correction of the number of cells in a well (``cell_count``).

The number of cells in a well, a proxy for confluence, shifts many features.
Control wells hold the same substance, so variation that follows their cell count
inside a plate and column is technical.
One bounded-influence slope per feature is fitted on that variation, in
plate-scaled units:

``slope = sum(w * z * y) / sum(w * z ** 2)``

where ``z`` is the log cell count and ``y`` the feature of a control well, both
centered within plate, column, control and kind of cells (wells of one kind,
such as one donor, from the biology columns of the experiment file), and
``w = min(1, limit / |z|)`` with ``limit = 3 * 1.4826 * median(|z|)`` (or
``w = 1`` when ``z = 0`` or the MAD is 0).

**Which count is adjusted is a choice with flaws, so the default adjusts nothing.**
A compound well's count is partly technical (plating, position) and partly the
compound's own effect, such as toxicity or slowed growth, which is biology.
The ``mode`` decides:

- ``none`` (default): the effect is tested and reported, nothing is fitted.
- ``technical``: every well is adjusted by the log count that its plate and
  position predict (a row-plus-column map of the plate-centered log counts of all
  wells, fitted by median backfitting), not by its own count. A compound's effect
  on its own well's count is not adjusted. Flaws: it overlaps with the tilt, which
  already removes what follows position; and the count map is tied to the
  compounds where they always sit at the same positions (one plate layout).
- ``observed``: every well is adjusted by its own log count, centered on its
  plate's compound wells of its kind of cells (compound wells) or within plate,
  column and kind of cells (control wells), clipped to the plate's 5th to 95th
  percentiles. This is step 7 of the pccma neuroblastoma pipeline. Flaw: it
  removes the part of a compound's effect that works through cell number.

Wells without a cell count are not adjusted in ``observed`` mode.
"""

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
    CELL_COUNT_WINSOR_QUANTILES,
    MAD_TO_STANDARD_DEVIATION,
    MIN_CONTROL_WELLS_PER_PLATE,
    N_PERMUTATIONS,
    RANDOM_SEED,
)
from cytodxrx.group_statistics import center_within_groups, clip_to_group_quantiles
from cytodxrx.permutation_tests import permutation_evidence
from cytodxrx.plate import row_label
from cytodxrx.position_map import backfit_median_map

NONE = "none"
TECHNICAL = "technical"
OBSERVED = "observed"
MODES = (NONE, TECHNICAL, OBSERVED)


_MODE_NOTES = {
    TECHNICAL: (
        "every well is adjusted by the log count its plate and position predict, "
        "not by its own count; this overlaps with the tilt, and where compounds "
        "always sit at the same positions the count map is tied to them"
    ),
    OBSERVED: (
        "every well is adjusted by its own count, which removes the part of a "
        "compound's effect that works through cell number, such as toxicity"
    ),
}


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


def _control_groups(context: CorrectionContext, wells: np.ndarray) -> np.ndarray:
    """Label the given control wells by plate, column, control and kind of cells.

    Wells of one label hold the same control on the same cells, so their count
    differences are technical. Two kinds of cells in one column (such as two
    donors), or two controls (such as DMSO and a positive control), are kept
    apart: their difference in count and features is biology.
    """
    return context.within_kind(context.plate, context.column, context.compound)[wells]


def _control_covariate(
    context: CorrectionContext, log_count: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the counted control wells and their centered log count.

    The log count is centered within plate, column, control and kind of cells, and not
    clipped, so that only count differences between control wells that hold the
    same substance on the same cells inform the slope.
    """
    counted_controls = np.where(context.is_control & np.isfinite(log_count))[0]
    plate_column_kind = _control_groups(context, counted_controls)
    centered_log_count = center_within_groups(
        log_count[counted_controls], plate_column_kind
    )
    return counted_controls, centered_log_count


def _control_leverage_weights(centered_log_count: np.ndarray) -> np.ndarray:
    """Return bounded-influence (Huber-style) weights in ``(0, 1]`` for controls.

    Down-weights extreme control log-count deviations beyond 3 robust SDs while
    keeping both normal-equation terms on the original predictor scale, so a
    true linear slope is preserved without inflation.
    """
    mad = float(np.median(np.abs(centered_log_count)))
    if mad <= 0:
        return np.ones_like(centered_log_count, dtype=float)
    limit = 3.0 * MAD_TO_STANDARD_DEVIATION * mad
    abs_x = np.abs(centered_log_count)
    return np.where(abs_x > limit, limit / np.maximum(abs_x, limit), 1.0)


def _observed_covariate(
    context: CorrectionContext,
    log_count: np.ndarray,
    counted_controls: np.ndarray,
    centered_log_count: np.ndarray,
) -> np.ndarray:
    """Return each well's own log count, centered and clipped.

    Compound wells are centered on the compound wells of their plate and kind
    of cells, clipped to that group's 5th to 95th percentiles, and bounded by
    the control wells' observed centered log-count range so slopes fitted on
    controls are not linearly extrapolated far outside control support.
    Control wells are centered within plate, column, control and kind of cells,
    and clipped to the 5th to 95th percentiles of their plate and kind.
    Wells without a count get 0.
    """
    covariate = np.zeros(context.n_wells)
    counted_compounds = np.where(context.is_compound & np.isfinite(log_count))[0]
    control_bound = float(np.max(np.abs(centered_log_count)))
    if len(counted_compounds):
        plates = context.within_kind(context.plate)[counted_compounds]
        plate_centered = center_within_groups(log_count[counted_compounds], plates)
        clipped = clip_to_group_quantiles(
            plate_centered, plates, CELL_COUNT_WINSOR_QUANTILES
        )
        if control_bound > 0:
            clipped = np.clip(clipped, -control_bound, control_bound)
        covariate[counted_compounds] = clipped
    control_plates = context.within_kind(context.plate)[counted_controls]
    covariate[counted_controls] = clip_to_group_quantiles(
        centered_log_count, control_plates, CELL_COUNT_WINSOR_QUANTILES
    )
    return covariate


def _position_predicted_log_count(
    context: CorrectionContext, log_count: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return the log count each well's position predicts, and the map's size.

    The log counts of all counted wells are centered within plate and kind of
    cells, and the control wells also within their control, so that a kind or a
    control that grows differently and sits at its own positions (biology) does
    not enter the map. A row-plus-column map is then fitted on them by median
    backfitting (as the tilt map). Every well in use gets the map at its
    position, whatever its own count.
    """
    counted = np.where(
        (context.is_compound | context.is_control) & np.isfinite(log_count)
    )[0]
    # the compound wells of a plate and kind form one group (compounds move
    # between layouts); each control forms its own
    substance = np.where(
        context.is_control, context.compound.astype(str), "compound wells"
    )
    groups = context.within_kind(context.plate, substance)[counted]
    plate_centered = center_within_groups(log_count[counted], groups)
    count_map = backfit_median_map(
        plate_centered[:, None],
        context.row[counted],
        context.column[counted] - 1,
        context.n_rows,
        context.n_columns,
    )
    in_use = context.is_compound | context.is_control
    covariate = np.zeros(context.n_wells)
    covariate[in_use] = count_map.at(context.row[in_use], context.column[in_use] - 1)[
        :, 0
    ]
    table = pd.DataFrame(
        {
            "position": [f"row {row_label(k)}" for k in range(context.n_rows)]
            + [f"column {k + 1}" for k in range(context.n_columns)],
            "log_count_level": np.concatenate(
                [count_map.row_level[:, 0], count_map.column_level[:, 0]]
            ),
        }
    )
    return covariate, table


@register_correction
class CellCountAdjustment(Correction):
    """Remove one slope per feature against the log cell count.

    Parameters
    ----------
    mode : str, optional
        ``none`` (the default; nothing is fitted), ``technical`` or ``observed``;
        see the module documentation for what each adjusts and its flaws.
    """

    technical_artifact = "cell_count"
    units = PLATE_SCALED_UNITS
    requires = ("control_column_offset", "control_interior_offset")

    def __init__(self, mode: str = NONE) -> None:
        if mode not in MODES:
            msg = f"cell count mode {mode!r} is not one of {list(MODES)}"
            raise ValueError(msg)
        self.mode = mode

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        """Test whether features follow the cell count of the control wells.

        The statistic is the squared correlation between the centered log count
        and each centered feature of the control wells, averaged over features;
        counts are shuffled within plate, column, control and kind of cells.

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
        plate_column_kind = _control_groups(context, counted_controls)
        plate_column_groups = list(
            pd.Series(plate_column_kind).groupby(plate_column_kind).indices.values()
        )
        if len(counted_controls) - len(plate_column_groups) < 2:  # noqa: PLR2004
            return Evidence.untested(
                "not enough within-group control degrees of freedom to test cell count"
            )
        centered_features = center_within_groups(
            values[counted_controls], plate_column_kind
        )
        feature_energy = (centered_features**2).sum(axis=0)
        varies = feature_energy > 0
        if not varies.any():
            return Evidence.untested("no feature varies among the control wells")
        centered_features = centered_features[:, varies]
        feature_energy = feature_energy[varies]
        count_energy = (centered_log_count**2).sum()

        def mean_squared_correlation(log_counts: np.ndarray) -> float:
            """Average over features of the squared correlation with the counts."""
            covariance = log_counts @ centered_features
            return float(np.mean(covariance**2 / (count_energy * feature_energy)))

        rng = np.random.default_rng(RANDOM_SEED)
        null = np.empty(N_PERMUTATIONS)
        for draw in range(N_PERMUTATIONS):
            # shuffling within plate, column, control and kind of cells keeps
            # each group's centered counts
            shuffled = centered_log_count.copy()
            for members in plate_column_groups:
                shuffled[members] = centered_log_count[rng.permutation(members)]
            null[draw] = mean_squared_correlation(shuffled)
        return permutation_evidence(
            mean_squared_correlation(centered_log_count),
            null,
            "squared correlation between the log cell count and the features of "
            "control wells, within plate, column, control and kind of cells",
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
            In mode ``none``, or without cell counts for at least three control
            wells.
        """
        if self.mode == NONE:
            msg = (
                "not adjusted: the cell count of a compound well can be the "
                "compound's own effect; set cell_count_adjustment to technical or "
                "observed to adjust it"
            )
            raise ValueError(msg)
        log_count = log_cell_count(context)
        counted_controls, centered_log_count = _control_covariate(context, log_count)
        if len(counted_controls) < MIN_CONTROL_WELLS_PER_PLATE:
            msg = "fewer than three control wells have a cell count"
            raise ValueError(msg)
        plate_column_kind = _control_groups(context, counted_controls)
        centered_features = center_within_groups(
            values[counted_controls], plate_column_kind
        )
        if not np.any(centered_log_count != 0):
            msg = (
                "the control wells' cell counts do not vary within plate, column "
                "and kind of cells"
            )
            raise ValueError(msg)
        # bounded-influence weighted least-squares slope through the origin
        weights = _control_leverage_weights(centered_log_count)
        weighted_x = weights * centered_log_count
        slope = (weighted_x[:, None] * centered_features).sum(axis=0) / (
            weighted_x * centered_log_count
        ).sum()

        if self.mode == TECHNICAL:
            covariate, count_map = _position_predicted_log_count(context, log_count)
            parameters = {
                "slopes": pd.DataFrame({"slope": slope}),
                "count map": count_map,
            }
        else:
            covariate = _observed_covariate(
                context, log_count, counted_controls, centered_log_count
            )
            parameters = {"slopes": pd.DataFrame({"slope": slope})}
        shift = -np.outer(covariate, slope)
        in_use = context.is_compound | context.is_control
        notes = [f"mode {self.mode}: {_MODE_NOTES[self.mode]}"]
        uncounted = int((in_use & ~np.isfinite(log_count)).sum())
        if uncounted and self.mode == OBSERVED:
            notes.append(f"{uncounted} wells have no cell count and are not corrected")
        return FittedCorrection(
            shift,
            np.ones(values.shape[1], dtype=bool),
            parameters=parameters,
            notes=notes,
        )
