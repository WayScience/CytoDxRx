"""The interface of a correction: detect, fit, and give back one shift per well.

Every correction in CytoDxRx is a constant per well and feature that is **added**
to the profiles, in their original units.
So the same constants apply to the median of a well and to every cell in it.

A correction class names the technical artifact it corrects and says:

- `Correction.detect`: whether the profiles show the artifact, as a permutation
  test with a statistic, its null mean and a p-value.
- `Correction.fit`: the shift of every well and feature that removes it.

Both read a `CorrectionContext`: the profiles lined up with the design table.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd

from cytodxrx.design import COMPOUND, PLATE, PLATEMAP, ROLE, WELL, Role
from cytodxrx.exceptions import ExperimentError
from cytodxrx.experiment import Experiment
from cytodxrx.plate import row_index
from cytodxrx.plate_layout import find_plate_layouts

ORIGINAL_UNITS = "original"
PLATE_SCALED_UNITS = "plate_scaled"


@dataclass(frozen=True)
class CorrectionContext:
    """The profiles lined up with the design, one entry per profile row.

    Attributes
    ----------
    features : tuple of str
        The feature columns.
    plate : numpy.ndarray
        The plate name of each well.
    well : numpy.ndarray
        The canonical well name, such as ``A01``.
    role : numpy.ndarray
        ``compound``, ``control`` or ``empty``.
    row : numpy.ndarray
        The zero-based row index.
    column : numpy.ndarray
        The one-based column number.
    compound : numpy.ndarray
        The compound identifier, or None.
    plate_layout : numpy.ndarray
        The plate layout number of the plate.
    cell_count : numpy.ndarray
        The number of cells in the well, NaN where it is unknown or not given.
    n_rows : int
        The number of rows of the plate format.
    n_columns : int
        The number of columns of the plate format.
    kind : numpy.ndarray, optional
        The kind of cells in each well, from the biology columns named in the
        experiment file (such as ``cell_type=failing``); by default every well is
        of one kind. Corrections compare only wells of one kind, so that a
        difference between kinds, which is biology, is never corrected.
    """

    features: tuple[str, ...]
    plate: np.ndarray
    well: np.ndarray
    role: np.ndarray
    row: np.ndarray
    column: np.ndarray
    compound: np.ndarray
    plate_layout: np.ndarray
    cell_count: np.ndarray
    n_rows: int
    n_columns: int
    kind: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Give every well the same kind of cells when none is given."""
        if self.kind is None:
            object.__setattr__(self, "kind", np.full(len(self.plate), "", dtype=object))

    @property
    def n_wells(self) -> int:
        """The number of profile rows."""
        return len(self.plate)

    def within_kind(self, *labels: np.ndarray) -> np.ndarray:
        """Label each well by the given labels and its kind of cells.

        Parameters
        ----------
        *labels : numpy.ndarray
            One label per well each, such as the plate and the column.

        Returns
        -------
        numpy.ndarray
            One integer label per well, the same exactly for wells that share
            every label and their kind of cells; used to compare or shuffle wells
            only within one kind. The labels number the distinct tuples of parts,
            so no plate or compound name can make two groups share a label.
        """
        parts = {
            f"part_{index}": pd.Series(np.asarray(label), dtype=object).map(str)
            for index, label in enumerate((*labels, self.kind))
        }
        groups = pd.DataFrame(parts).groupby(list(parts), sort=False, dropna=False)
        return groups.ngroup().to_numpy()

    @property
    def is_compound(self) -> np.ndarray:
        """Whether each well is a compound well."""
        return self.role == Role.COMPOUND.value

    @property
    def is_control(self) -> np.ndarray:
        """Whether each well is a control well."""
        return self.role == Role.CONTROL.value

    @property
    def compound_columns(self) -> tuple[int, ...]:
        """The columns that hold a compound well on any plate, sorted."""
        return tuple(sorted({int(c) for c in self.column[self.is_compound]}))

    @property
    def control_only_columns(self) -> tuple[int, ...]:
        """The columns that hold control wells and no compound well, sorted."""
        compound_columns = set(self.compound_columns)
        return tuple(
            sorted({int(c) for c in self.column[self.is_control]} - compound_columns)
        )


def build_correction_context(
    profiles: pd.DataFrame,
    experiment: Experiment,
    features: list[str],
    cell_count_column: str | None = None,
    kind_by_well: Mapping[tuple[str, str], str] | None = None,
) -> CorrectionContext:
    """Line up well-level profiles with the design of their experiment.

    Parameters
    ----------
    profiles : pandas.DataFrame
        Well-level profiles with ``Metadata_Plate`` and ``Metadata_Well``; see
        `cytodxrx.experiment.Experiment.check_profiles`.
    experiment : cytodxrx.experiment.Experiment
        The plate format and the design table.
    features : list of str
        The feature columns.
    cell_count_column : str, optional
        A column of ``profiles`` with the number of cells in each well.
    kind_by_well : mapping, optional
        The kind of cells of each well, keyed on platemap name and canonical well
        name, from `cytodxrx.position_effect_identifiability.biology_by_well`;
        by default every well is of one kind.

    Returns
    -------
    CorrectionContext
        One entry per row of ``profiles``, in the same order.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If a well of the profiles is not in the design, or the cell count column
        is missing.
    """
    wells = experiment.plate_format.normalize_all(profiles[WELL])
    keys = pd.DataFrame({PLATE: profiles[PLATE].to_numpy(), WELL: wells})
    design = experiment.design[
        [PLATE, WELL, ROLE, COMPOUND, "Metadata_Row", "Metadata_Column", PLATEMAP]
    ]
    layouts = find_plate_layouts(experiment.design).set_index(PLATE).squeeze("columns")
    lined_up = keys.merge(design, on=[PLATE, WELL], how="left", validate="one_to_one")
    if lined_up[ROLE].isna().any():
        missing = lined_up.loc[lined_up[ROLE].isna(), [PLATE, WELL]].head(5)
        msg = (
            f"wells in the profiles but not in the design: {missing.to_dict('records')}"
        )
        raise ExperimentError(msg)
    if cell_count_column is None:
        cell_count = np.full(len(profiles), np.nan)
    elif cell_count_column not in profiles.columns:
        msg = f"the profiles have no cell count column {cell_count_column!r}"
        raise ExperimentError(msg)
    else:
        raw_counts = profiles[cell_count_column]
        parsed_counts = pd.to_numeric(raw_counts, errors="coerce")
        invalid_counts = parsed_counts.isna() & raw_counts.notna()
        if invalid_counts.any():
            msg = (
                f"cell count column {cell_count_column!r} has non-numeric values: "
                f"{raw_counts[invalid_counts].head(5).tolist()}"
            )
            raise ExperimentError(msg)
        cell_count = parsed_counts.to_numpy(dtype=float)
    return CorrectionContext(
        features=tuple(features),
        plate=lined_up[PLATE].astype(str).to_numpy(),
        well=lined_up[WELL].to_numpy(),
        role=lined_up[ROLE].to_numpy(),
        row=np.array([row_index(label) for label in lined_up["Metadata_Row"]]),
        column=lined_up["Metadata_Column"].to_numpy(dtype=int),
        compound=lined_up[COMPOUND].to_numpy(),
        plate_layout=lined_up[PLATE].map(layouts).to_numpy(dtype=int),
        cell_count=cell_count,
        n_rows=experiment.plate_format.n_rows,
        n_columns=experiment.plate_format.n_columns,
        kind=np.array(
            [
                (kind_by_well or {}).get((platemap, well), "")
                for platemap, well in zip(
                    lined_up[PLATEMAP], lined_up[WELL], strict=True
                )
            ],
            dtype=object,
        ),
    )


@dataclass(frozen=True)
class Evidence:
    """The result of a detection test.

    Attributes
    ----------
    statistic : float
        The observed statistic; larger means more of the artifact.
    null_mean : float
        The mean of the statistic over the permutations, the level expected
        without the artifact.
    p_value : float
        ``(1 + permutations at least as large) / (1 + n_permutations)``.
    n_permutations : int
        The number of permutations.
    description : str
        What the statistic measures, in words.
    tested : bool
        False when the design or the data cannot test the artifact; the other
        fields are then 0, 1 and the reason.
    """

    statistic: float
    null_mean: float
    p_value: float
    n_permutations: int
    description: str
    tested: bool = True

    @classmethod
    def untested(cls, reason: str) -> "Evidence":
        """Return evidence for an artifact that cannot be tested.

        Parameters
        ----------
        reason : str
            Why the artifact cannot be tested.

        Returns
        -------
        Evidence
            A p-value of 1, so the artifact is never found.
        """
        return cls(0.0, 0.0, 1.0, 0, reason, tested=False)


@dataclass
class FittedCorrection:
    """What `Correction.fit` returns.

    Attributes
    ----------
    shift : numpy.ndarray
        The constant to add to every well (rows of the context) and feature, in
        the units the correction works in; wells and features that are not
        corrected have 0.
    corrected_features : numpy.ndarray
        Whether each feature is corrected.
    parameters : dict of str to pandas.DataFrame
        Small tables that describe the fit, such as amplitudes, for the report.
    notes : list of str
        What a person should know about the fit.
    """

    shift: np.ndarray
    corrected_features: np.ndarray
    parameters: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Correction(ABC):
    """A correction of one technical artifact.

    Subclasses set `technical_artifact`, `units` and `requires`, and implement
    `detect` and `fit`.
    """

    technical_artifact: ClassVar[str]
    """The name of the artifact, as in the correction plan."""

    units: ClassVar[str] = ORIGINAL_UNITS
    """``original``, or ``plate_scaled`` when the correction works on values
    scaled per plate on their controls; its shift is then turned back into
    original units by the controller."""

    requires: ClassVar[tuple[str, ...]] = ()
    """Artifacts whose correction, when it is used, must be applied before this
    one is fitted."""

    @abstractmethod
    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        """Test whether the profiles show the artifact.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in the units of the correction, after the
            corrections that come before it.
        context : CorrectionContext
            The design of every well.

        Returns
        -------
        Evidence
            The permutation test.
        """

    @abstractmethod
    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        """Fit the shift that removes the artifact.

        Parameters
        ----------
        values : numpy.ndarray
            Wells by features, in the units of the correction, after the
            corrections that come before it.
        context : CorrectionContext
            The design of every well.

        Returns
        -------
        FittedCorrection
            The shift, in the units of the correction.
        """
