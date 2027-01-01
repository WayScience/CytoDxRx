"""Robust plate scaling: the units in which some corrections are estimated.

Plates differ in level and spread, so effects shared by plates are estimated after
each plate is centered on the median of its control wells and divided by their
scaled median absolute deviation (MAD), as pycytominer's ``mad_robustize`` does.
This is not normalization: corrections are turned back into original units, and
the profiles CytoDxRx returns are not scaled.

A feature that does not vary in the control wells of every plate cannot be
scaled; `variant_features` says which features can.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cytodxrx.decision_rules import (
    MAD_TO_STANDARD_DEVIATION,
    MIN_ABS_COEFFICIENT_OF_VARIATION,
    MIN_CONTROL_WELLS_PER_PLATE,
    SCALE_EPSILON,
)
from cytodxrx.exceptions import ExperimentError


@dataclass(frozen=True)
class PlateScale:
    """The center and scale of every plate and feature.

    Attributes
    ----------
    plates : tuple of str
        The plates, in the order of the rows of ``center`` and ``scale``.
    center : numpy.ndarray
        Plates by features: the median of the control wells.
    scale : numpy.ndarray
        Plates by features: 1.4826 times the MAD of the control wells.
    """

    plates: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray

    def rows_for(self, plate_of_each_well: np.ndarray) -> np.ndarray:
        """Return the row of ``center`` and ``scale`` for each well.

        Parameters
        ----------
        plate_of_each_well : numpy.ndarray
            The plate of each well.

        Returns
        -------
        numpy.ndarray
            Integer indexes into the plates.
        """
        index = {plate: i for i, plate in enumerate(self.plates)}
        return np.array([index[plate] for plate in plate_of_each_well])

    def to_scaled(
        self, values: np.ndarray, plate_of_each_well: np.ndarray
    ) -> np.ndarray:
        """Scale values: ``(values - center) / (scale + 1e-18)``.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in original units.
        plate_of_each_well : numpy.ndarray
            The plate of each well.

        Returns
        -------
        numpy.ndarray
            The scaled values.
        """
        rows = self.rows_for(plate_of_each_well)
        return (values - self.center[rows]) / (self.scale[rows] + SCALE_EPSILON)

    def shift_to_original(
        self, shift: np.ndarray, plate_of_each_well: np.ndarray
    ) -> np.ndarray:
        """Turn a shift in scaled units into original units.

        A shift is a difference, so only the scale applies, not the center.

        Parameters
        ----------
        shift : numpy.ndarray
            Wells by features, in scaled units.
        plate_of_each_well : numpy.ndarray
            The plate of each well.

        Returns
        -------
        numpy.ndarray
            The shift in original units.
        """
        return shift * self.scale[self.rows_for(plate_of_each_well)]

    def to_table(self, features: list[str]) -> pd.DataFrame:
        """Return the center and scale as a long table.

        Parameters
        ----------
        features : list of str
            The feature names of the columns.

        Returns
        -------
        pandas.DataFrame
            Two rows per plate (``statistic`` ``center`` and ``scale``), with
            ``Metadata_Plate`` and one column per feature.
        """
        rows = []
        for i, plate in enumerate(self.plates):
            for statistic, values in (
                ("center", self.center[i]),
                ("scale", self.scale[i]),
            ):
                rows.append(
                    {
                        "Metadata_Plate": plate,
                        "statistic": statistic,
                        **dict(zip(features, values, strict=True)),
                    }
                )
        return pd.DataFrame(rows)


def _control_wells_by_plate(
    plate_of_each_well: np.ndarray, is_control: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the control wells of each plate, raising if a plate has too few."""
    plates = pd.unique(plate_of_each_well)
    controls = {
        plate: np.where((plate_of_each_well == plate) & is_control)[0]
        for plate in plates
    }
    too_few = {
        plate: len(index)
        for plate, index in controls.items()
        if len(index) < MIN_CONTROL_WELLS_PER_PLATE
    }
    if too_few:
        fewest = MIN_CONTROL_WELLS_PER_PLATE
        msg = f"plates with fewer than {fewest} control wells: {too_few}"
        raise ExperimentError(msg)
    return controls


def _centered_control_residuals(
    control_values: np.ndarray, strata: np.ndarray | None
) -> np.ndarray:
    """Return control residuals centered within replicated strata.

    Singleton strata (1 well) always have zero residual and provide no spread
    information, so they are excluded from the noise pool; if no stratum has at
    least two wells, returns an array of zeros (resulting in MAD 0).
    """
    if strata is None:
        return control_values - np.median(control_values, axis=0)
    parts = [
        control_values[members] - np.median(control_values[members], axis=0)
        for label in dict.fromkeys(strata)
        if int((members := strata == label).sum()) >= 2  # noqa: PLR2004
    ]
    if not parts:
        return np.zeros((1, control_values.shape[1]), dtype=float)
    return np.vstack(parts)


def fit_plate_scale(
    values: np.ndarray,
    plate_of_each_well: np.ndarray,
    is_control: np.ndarray,
    stratum: np.ndarray | None = None,
) -> PlateScale:
    """Fit the center and scale of every plate on its control wells.

    Uses the median and ``1.4826 * MAD`` (Rousseeuw & Croux 1993). When
    ``stratum`` is given (for example, control identity and cell kind), the MAD
    is computed on within-stratum centered control residuals so biological
    differences between controls or cell kinds do not inflate the technical
    scale.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, in original units.
    plate_of_each_well : numpy.ndarray
        The plate of each well.
    is_control : numpy.ndarray
        Whether each well is a control well.
    stratum : numpy.ndarray, optional
        Stratum label per well (such as control and cell kind) used to center
        control residuals before computing MAD.

    Returns
    -------
    PlateScale
        The median and 1.4826 times the MAD of the control wells of each plate.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If a plate has fewer than three control wells.
    """
    controls = _control_wells_by_plate(plate_of_each_well, is_control)
    centers, scales = [], []
    for index in controls.values():
        control_values = values[index]
        center = np.median(control_values, axis=0)
        residuals = _centered_control_residuals(
            control_values, None if stratum is None else stratum[index]
        )
        mad = np.median(np.abs(residuals), axis=0)
        centers.append(center)
        scales.append(MAD_TO_STANDARD_DEVIATION * mad)
    return PlateScale(tuple(controls), np.array(centers), np.array(scales))


def variant_features(
    values: np.ndarray,
    plate_of_each_well: np.ndarray,
    is_control: np.ndarray,
    stratum: np.ndarray | None = None,
) -> np.ndarray:
    """Say which features vary in the control wells of every plate.

    A feature varies on a plate when its raw MAD over the control wells is
    strictly positive and either its control median is 0 (signed features such
    as correlations or orientations) or its absolute MAD over median exceeds
    `cytodxrx.decision_rules.MIN_ABS_COEFFICIENT_OF_VARIATION`.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, in original units.
    plate_of_each_well : numpy.ndarray
        The plate of each well.
    is_control : numpy.ndarray
        Whether each well is a control well.
    stratum : numpy.ndarray, optional
        Stratum label per well (such as control and cell kind) used to center
        control residuals before computing MAD.

    Returns
    -------
    numpy.ndarray
        One boolean per feature.
    """
    controls = _control_wells_by_plate(plate_of_each_well, is_control)
    varies = np.ones(values.shape[1], dtype=bool)
    for index in controls.values():
        control_values = values[index]
        median = np.median(control_values, axis=0)
        residuals = _centered_control_residuals(
            control_values, None if stratum is None else stratum[index]
        )
        mad = np.median(np.abs(residuals), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.abs(mad / median)
        ratio = np.where(np.isfinite(ratio), ratio, 0.0)
        varies &= (mad > 0) & (
            (median == 0) | (ratio > MIN_ABS_COEFFICIENT_OF_VARIATION)
        )
    return varies
