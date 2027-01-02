"""The controller: detect and fit the corrections in their fixed order.

`run_corrections` keeps the state of a run: the values after the corrections so
far, the plate scale, and which corrections were applied before each fit.
Each correction is tested on the values left by the corrections before it, and
it is applied to those values (so the next correction sees its effect) only when
it is found and its design allows it, or when the caller forces it.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cytodxrx.correction import (
    PLATE_SCALED_UNITS,
    Correction,
    CorrectionContext,
    Evidence,
    build_correction_context,
)
from cytodxrx.correction_registry import correction_class, ordered
from cytodxrx.correction_table import build_correction_table
from cytodxrx.decision_rules import SIGNIFICANCE_LEVEL
from cytodxrx.experiment import Experiment
from cytodxrx.plate_scaling import PlateScale, fit_plate_scale, variant_features
from cytodxrx.tables import TableFrame, as_pandas


def found(evidence: Evidence) -> bool:
    """Say whether a test found its artifact.

    Parameters
    ----------
    evidence : cytodxrx.correction.Evidence
        The result of a detection test.

    Returns
    -------
    bool
        True when the artifact was tested and its p-value is below
        `cytodxrx.decision_rules.SIGNIFICANCE_LEVEL`.
    """
    return evidence.tested and evidence.p_value <= SIGNIFICANCE_LEVEL


@dataclass
class ArtifactResult:
    """The detection and the fit of one artifact in a run.

    Attributes
    ----------
    technical_artifact : str
        The artifact.
    evidence : cytodxrx.correction.Evidence
        The detection test.
    applied : bool
        Whether the correction was applied before the next one was fitted.
    applied_before : tuple of str
        The artifacts whose corrections were applied before this one was tested
        and fitted.
    shift : numpy.ndarray or None
        Wells by features, the constant to add in original units; None when the
        artifact could not be fitted.
    corrected_features : numpy.ndarray or None
        Whether each feature is corrected.
    parameters : dict of str to pandas.DataFrame
        Small tables that describe the fit.
    notes : list of str
        What a person should know about the fit.
    evidence_after : cytodxrx.correction.Evidence or None
        The same test on the values after every applied correction, when the run
        was asked to check; a check, not a calibrated test, since a correction
        fitted on the same wells removes what the test looks for.
    """

    technical_artifact: str
    evidence: Evidence
    applied: bool
    applied_before: tuple[str, ...]
    shift: np.ndarray | None
    corrected_features: np.ndarray | None
    parameters: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    evidence_after: Evidence | None = None


@dataclass
class CorrectionRun:
    """The result of `run_corrections`.

    Attributes
    ----------
    context : cytodxrx.correction.CorrectionContext
        The design of every well.
    features : list of str
        The feature columns.
    finite_features : numpy.ndarray
        Whether each feature is finite in every well; others are never corrected.
    results : list of ArtifactResult
        One per artifact, in the correction order.
    plate_scale : cytodxrx.plate_scaling.PlateScale or None
        The scale of the plate-scaled corrections, if any ran.
    scaled_features : numpy.ndarray or None
        The features that the plate-scaled corrections could use.
    corrected_values : numpy.ndarray
        Wells by features after the applied corrections, in original units.
    """

    context: CorrectionContext
    features: list[str]
    finite_features: np.ndarray
    results: list[ArtifactResult]
    plate_scale: PlateScale | None
    scaled_features: np.ndarray | None
    corrected_values: np.ndarray

    def result(self, technical_artifact: str) -> ArtifactResult:
        """Return the result of one artifact.

        Parameters
        ----------
        technical_artifact : str
            The artifact.

        Returns
        -------
        ArtifactResult
            Its detection and fit.

        Raises
        ------
        KeyError
            If the artifact was not part of the run.
        """
        for result in self.results:
            if result.technical_artifact == technical_artifact:
                return result
        raise KeyError(technical_artifact)

    def correction_table(self, technical_artifact: str, run_id: str) -> pd.DataFrame:
        """Return the correction table of one artifact.

        Parameters
        ----------
        technical_artifact : str
            The artifact.
        run_id : str
            The discover run, written in the table.

        Returns
        -------
        pandas.DataFrame
            In the standard format of `cytodxrx.correction_table`.

        Raises
        ------
        ValueError
            If the artifact could not be fitted.
        """
        result = self.result(technical_artifact)
        if result.shift is None or result.corrected_features is None:
            msg = f"{technical_artifact} was not fitted"
            raise ValueError(msg)
        return build_correction_table(
            self.context.plate,
            self.context.well,
            result.shift,
            self.features,
            result.corrected_features,
            run_id=run_id,
            technical_artifact=technical_artifact,
        )


def _embed(partial: np.ndarray, columns: np.ndarray, n_features: int) -> np.ndarray:
    """Put a wells-by-subset array into a wells-by-all-features array of zeros."""
    full = np.zeros((partial.shape[0], n_features))
    full[:, columns] = partial
    return full


class _PlateScaledUnits:
    """The plate scale of a run, fitted once when the first scaled correction runs."""

    def __init__(self, context: CorrectionContext, finite_columns: np.ndarray) -> None:
        """Hold the context and the finite features; the scale is fitted later."""
        self.context = context
        self.finite_columns = finite_columns
        self.in_use = context.role != "empty"
        self.scale: PlateScale | None = None
        self.columns: np.ndarray | None = None

    def fit(self, current: np.ndarray) -> None:
        """Fit the scale on the current values, if it is not fitted yet."""
        if self.scale is not None:
            return
        in_use = self.in_use
        stratum = self.context.within_kind(self.context.compound)[in_use]
        varies = variant_features(
            current[np.ix_(in_use, self.finite_columns)],
            self.context.plate[in_use],
            self.context.is_control[in_use],
            stratum=stratum,
        )
        self.columns = self.finite_columns[varies]
        self.scale = fit_plate_scale(
            current[np.ix_(in_use, self.columns)],
            self.context.plate[in_use],
            self.context.is_control[in_use],
            stratum=stratum,
        )

    def to_scaled(self, current: np.ndarray) -> np.ndarray:
        """Scale the current values of the usable features; empty wells are 0."""
        assert self.columns is not None
        assert self.scale is not None
        work = np.zeros((self.context.n_wells, len(self.columns)))
        work[self.in_use] = self.scale.to_scaled(
            current[np.ix_(self.in_use, self.columns)], self.context.plate[self.in_use]
        )
        return work

    def shift_to_original(self, shift: np.ndarray) -> np.ndarray:
        """Turn a scaled shift into original units; empty wells get 0."""
        assert self.scale is not None
        original = np.zeros_like(shift)
        original[self.in_use] = self.scale.shift_to_original(
            shift[self.in_use], self.context.plate[self.in_use]
        )
        return original

    def mask(self, n_features: int) -> np.ndarray | None:
        """Return which features the scaled corrections use, if the scale exists."""
        if self.columns is None:
            return None
        mask = np.zeros(n_features, dtype=bool)
        mask[self.columns] = True
        return mask


def run_corrections(  # noqa: PLR0913 - five keyword-only options
    profiles: TableFrame,
    experiment: Experiment,
    features: list[str],
    technical_artifacts: list[str],
    *,
    cell_count_column: str | None = None,
    apply_when: Callable[[str, Evidence], bool] | None = None,
    correction_options: Mapping[str, Mapping[str, object]] | None = None,
    kind_by_well: Mapping[tuple[str, str], str] | None = None,
    check_after: bool = False,
) -> CorrectionRun:
    """Detect and fit corrections in their fixed order.

    Parameters
    ----------
    profiles : polars.DataFrame or pandas.DataFrame
        Well-level profiles in original units; see
        `cytodxrx.experiment.Experiment.check_profiles`.
    experiment : cytodxrx.experiment.Experiment
        The plate format and the design table.
    features : list of str
        The feature columns.
    technical_artifacts : list of str
        The artifacts to test and fit, in any order.
    cell_count_column : str, optional
        A column of ``profiles`` with the number of cells in each well.
    apply_when : callable, optional
        Takes an artifact and its evidence and says whether to apply its
        correction before the next one is fitted; by default when `found`.
    correction_options : mapping, optional
        Keyword arguments for the correction class of an artifact, such as
        ``{"cell_count": {"mode": "technical"}}``.
    kind_by_well : mapping, optional
        The kind of cells of each well, keyed on platemap name and canonical well
        name, as inspect finds it; the corrections compare only wells of one
        kind. By default every well is of one kind.
    check_after : bool, optional
        Whether to run every test again on the values after all the applied
        corrections, into `ArtifactResult.evidence_after`.

    Returns
    -------
    CorrectionRun
        The detection and the fit of every artifact.
    """
    profiles = as_pandas(profiles)
    apply_when = apply_when or (lambda _name, evidence: found(evidence))
    context = build_correction_context(
        profiles, experiment, features, cell_count_column, kind_by_well
    )
    values = profiles[features].to_numpy(dtype=float)
    # empty wells are never used or corrected; a feature with a value that is
    # not finite in a well in use is left out of every correction
    in_use = context.role != "empty"
    finite_features = np.isfinite(values[in_use]).all(axis=0)
    finite_columns = np.where(finite_features)[0]
    current = np.where(np.isfinite(values), values, 0.0)
    scaled_units = _PlateScaledUnits(context, finite_columns)
    applied: list[str] = []
    results: list[ArtifactResult] = []
    corrections = {}

    def working_values(correction: Correction) -> tuple[np.ndarray, np.ndarray]:
        """Return the columns a correction uses and the current values it sees."""
        if correction.units == PLATE_SCALED_UNITS:
            # the scale is fitted once, on the values left by the corrections so
            # far, and shared by every plate-scaled correction
            scaled_units.fit(current)
            assert scaled_units.columns is not None
            return scaled_units.columns, scaled_units.to_scaled(current)
        return finite_columns, current[:, finite_columns]

    for name in ordered(technical_artifacts):
        options = (correction_options or {}).get(name, {})
        correction = correction_class(name)(**options)
        corrections[name] = correction
        is_scaled = correction.units == PLATE_SCALED_UNITS
        columns, work = working_values(correction)
        evidence = correction.detect(work, context)
        try:
            fitted = correction.fit(work, context)
        except ValueError as error:
            results.append(
                ArtifactResult(
                    name,
                    evidence,
                    applied=False,
                    applied_before=tuple(applied),
                    shift=None,
                    corrected_features=None,
                    notes=[f"not fitted: {error}"],
                )
            )
            continue
        shift = (
            scaled_units.shift_to_original(fitted.shift) if is_scaled else fitted.shift
        )
        shift = np.where(in_use[:, None], shift, 0.0)
        full_shift = _embed(shift, columns, len(features))
        corrected = np.zeros(len(features), dtype=bool)
        corrected[columns] = fitted.corrected_features
        apply_it = bool(apply_when(name, evidence))
        results.append(
            ArtifactResult(
                name,
                evidence,
                apply_it,
                tuple(applied),
                full_shift,
                corrected,
                fitted.parameters,
                fitted.notes,
            )
        )
        if apply_it:
            # the next correction is tested and fitted on the corrected values
            current = current + full_shift
            applied.append(name)
    if check_after:
        for result in results:
            correction = corrections[result.technical_artifact]
            result.evidence_after = correction.detect(
                working_values(correction)[1], context
            )
    return CorrectionRun(
        context=context,
        features=list(features),
        finite_features=finite_features,
        results=results,
        plate_scale=scaled_units.scale,
        scaled_features=scaled_units.mask(len(features)),
        # a value that was not finite is returned as it was, not as the 0 used
        # while fitting
        corrected_values=np.where(np.isfinite(values), current, values),
    )
