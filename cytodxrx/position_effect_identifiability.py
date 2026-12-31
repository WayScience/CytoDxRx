"""Whether each position effect can be corrected without removing biology.

CytoDxRx corrects a technical artifact only if the plate design gives a way to
estimate it that cannot also be the biology of interest.
If the biology sits at the same positions as the technical factor, a correction
could remove that biology, and the artifact is not corrected.

Every position effect compares groups of well positions, for example the rows,
or the outer ring against the interior.
Two groups can be compared without biology in one of two ways:

- **by design**: the same biology sits in both groups, so their difference is
  technical. The same biology is the same control (the same control value or
  solvent, on the same kind of cells) or the same compound (on the same kind of
  cells).
- **under an assumption**: both groups hold compounds on the same kind of cells,
  and which compounds sit where changes between plate layouts, so compound
  effects are not tied to positions. This assumes that compounds are placed
  independently of what they do; `cytodxrx.compound_placement` looks for evidence
  against it.

Groups that can be linked, directly or through other groups, form one estimable
set. A position effect gets:

- **by design** when the groups in use are all linked by the same biology;
- **under an assumption** when they are all linked once compound placement is
  counted;
- **not identifiable** otherwise: some groups can only be compared through
  biology that is fixed to them, such as a cell type that always sits in its own
  columns, or compounds that always sit in other columns than the controls.
  CytoDxRx does not correct these.

What counts as biology depends on the hypothesis, which the platemap cannot tell.
The compound is always biology. Other biology, the *kind of cells*, comes from the
platemap columns that the analyst names (``biology_columns`` in the experiment
file), such as a cell type; `biology_by_well` turns them into a kind for every
well. When the analyst names none, inspect falls back to the columns that differ
among the control wells (`find_control_well_differences`) and says so.
Without such columns all wells are of one kind.

The groups of each position effect are:

=========================== ==================================================
technical artifact          groups
=========================== ==================================================
``control_column_offset``   the columns that hold only controls (their control
                            wells)
``control_interior_offset`` the wells of those columns, against the wells of
                            the compound columns
``tilt``                    the rows (all wells), and the columns of the
                            compound wells (the tilt corrects controls by row
                            only); the weaker of the two
``row_parity``              odd rows and even rows
``column_parity``           odd columns and even columns
``edge``                    the outer ring and the interior
``row_effect``              the rows
``column_effect``           the columns
``quadrant``                the four quadrants
``local_spatial``           the single well positions
=========================== ==================================================

The grades are for the whole experiment, over all plate layouts.
The two control-column offsets are fitted plate by plate (or layout by layout),
so they are graded on each platemap alone and get the weakest of those grades:
one platemap's shared controls cannot vouch for another's.
One plate stands for each platemap, so two platemaps with the same compounds
but their kinds of cells placed differently are both graded.
Cell count is not graded here, because it does not depend on the design alone.
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd

from cytodxrx.design import (
    COLUMN,
    COMPOUND,
    PLATE,
    PLATEMAP,
    ROLE,
    ROW,
    SOLVENT,
    WELL,
    Role,
)
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat, canonical_well_name, row_index
from cytodxrx.plate_layout import find_plate_layouts


class Identifiability(StrEnum):
    """The three grades, from the weakest to the strongest."""

    NOT_IDENTIFIABLE = "not_identifiable"
    UNDER_ASSUMPTION = "under_assumption"
    BY_DESIGN = "by_design"


POSITION_EFFECTS = (
    "control_column_offset",
    "control_interior_offset",
    "tilt",
    "row_parity",
    "column_parity",
    "edge",
    "row_effect",
    "column_effect",
    "quadrant",
    "local_spatial",
)

_STRENGTH = list(Identifiability).index
_GROUPS_TO_COMPARE = 2

SAME_BIOLOGY = (
    "the same control or compound on the same kind of cells holds the same biology"
)
COMPOUNDS_PLACED_INDEPENDENTLY = (
    "compounds are placed independently of position, and differently in each "
    "plate layout"
)


def weaker(first: Identifiability, second: Identifiability) -> Identifiability:
    """Return the weaker of two grades.

    Parameters
    ----------
    first, second : Identifiability
        The grades to compare.

    Returns
    -------
    Identifiability
        ``not_identifiable`` is weaker than ``under_assumption``, which is weaker
        than ``by_design``.
    """
    return min(first, second, key=_STRENGTH)


@dataclass(frozen=True)
class _Wells:
    """The wells in use of one plate per platemap, with their biology.

    Plates of one platemap hold the same thing in every well, so one plate stands
    for each platemap. Each attribute has one entry per well.
    """

    platemap: list[str]
    layout: list[int]
    row: list[int]
    """Zero-based."""
    column: list[int]
    """Zero-based."""
    is_control: list[bool]
    biology: list[str]
    """The same text for the same control or compound on the same kind of cells."""
    kind: list[str]
    """The kind of cells, from the biology columns; empty without them."""


class _LinkedGroups:
    """Which groups of positions are linked, directly or through other groups.

    A union-find: each group points to a representative, and linking two groups
    makes their representatives the same.
    """

    def __init__(self, groups: set[Hashable]) -> None:
        """Start with every group linked only to itself."""
        self.representative = {group: group for group in groups}

    def find(self, group: Hashable) -> Hashable:
        """Return the representative of a group's linked set."""
        while self.representative[group] != group:
            # point each group visited at its grandparent, to keep paths short
            self.representative[group] = self.representative[self.representative[group]]
            group = self.representative[group]
        return group

    def link(self, groups: set[Hashable]) -> None:
        """Link all of these groups together."""
        members = list(groups)
        for group in members[1:]:
            self.representative[self.find(group)] = self.find(members[0])

    def all_linked(self) -> bool:
        """Say whether every group is linked to every other."""
        return len({self.find(group) for group in self.representative}) == 1


def _grade(
    wells: _Wells, group_of_each_well: Sequence[Hashable], compared: list[bool]
) -> Identifiability:
    """Grade a comparison of groups of positions over the compared wells.

    Parameters
    ----------
    wells : _Wells
        The wells in use.
    group_of_each_well : list
        The group of each well, such as its row.
    compared : list of bool
        Which wells take part in the comparison.

    Returns
    -------
    Identifiability
        By design when the same biology links every group, under an assumption
        when compound placement completes the links, and not identifiable
        otherwise (or with fewer than two groups).
    """
    compared_wells = [index for index, keep in enumerate(compared) if keep]
    groups = {group_of_each_well[index] for index in compared_wells}
    if len(groups) < _GROUPS_TO_COMPARE:
        return Identifiability.NOT_IDENTIFIABLE
    linked = _LinkedGroups(groups)

    # by design: the same control or compound on the same cells links its groups
    groups_by_biology: dict[str, set[Hashable]] = {}
    for index in compared_wells:
        groups_by_biology.setdefault(wells.biology[index], set()).add(
            group_of_each_well[index]
        )
    for groups_with_this_biology in groups_by_biology.values():
        linked.link(groups_with_this_biology)
    if linked.all_linked():
        return Identifiability.BY_DESIGN

    # under an assumption: compound wells on one kind of cells link their groups
    # when which compound sits in which group changes between plate layouts
    placements_by_kind: dict[str, dict[int, set[tuple[Hashable, str]]]] = {}
    for index in compared_wells:
        if wells.is_control[index]:
            continue
        placements_by_kind.setdefault(wells.kind[index], {}).setdefault(
            wells.layout[index], set()
        ).add((group_of_each_well[index], wells.biology[index]))
    for placement_by_layout in placements_by_kind.values():
        distinct_placements = {
            frozenset(placement) for placement in placement_by_layout.values()
        }
        if len(distinct_placements) >= _GROUPS_TO_COMPARE:
            linked.link(
                {
                    group
                    for placement in placement_by_layout.values()
                    for group, _ in placement
                }
            )
    if linked.all_linked():
        return Identifiability.UNDER_ASSUMPTION
    return Identifiability.NOT_IDENTIFIABLE


def _wells_in_use(
    experiment: Experiment, kind_by_well: dict[tuple[str, str], str]
) -> _Wells:
    """Collect the wells in use of one plate per platemap, with their biology."""
    design = experiment.design
    layout_by_plate = find_plate_layouts(design).set_index(PLATE).squeeze("columns")
    representatives = design.drop_duplicates(PLATEMAP)[PLATE]
    wells = design[
        design[PLATE].isin(representatives) & (design[ROLE] != Role.EMPTY.value)
    ]
    kinds = [
        kind_by_well.get((platemap, well), "")
        for platemap, well in zip(wells["Metadata_Platemap"], wells[WELL], strict=True)
    ]
    is_control = (wells[ROLE] == Role.CONTROL.value).tolist()
    # a control is named by its control value, or by its solvent when it has none
    substance = [
        f"control {compound if isinstance(compound, str) else solvent}"
        if control
        else f"compound {compound}"
        for control, compound, solvent in zip(
            is_control, wells[COMPOUND], wells[SOLVENT], strict=True
        )
    ]
    return _Wells(
        platemap=wells[PLATEMAP].astype(str).tolist(),
        layout=wells[PLATE].map(layout_by_plate).astype(int).tolist(),
        row=[row_index(label) for label in wells[ROW]],
        column=[int(column) - 1 for column in wells[COLUMN]],
        is_control=is_control,
        biology=[
            f"{name} | {kind}" for name, kind in zip(substance, kinds, strict=True)
        ],
        kind=kinds,
    )


def _grade_all(wells: _Wells, plate_format: PlateFormat) -> dict[str, Identifiability]:
    """Grade every position effect; the groups are listed at the top of the module."""
    every_well = [True] * len(wells.row)
    is_compound = [not control for control in wells.is_control]
    compound_columns = {
        column
        for column, compound in zip(wells.column, is_compound, strict=True)
        if compound
    }
    control_columns = {
        column
        for column, control in zip(wells.column, wells.is_control, strict=True)
        if control
    }
    control_only_columns = control_columns - compound_columns
    in_control_only_column = [column in control_only_columns for column in wells.column]
    outer_or_interior = [
        "outer" if outer else "interior" for outer in in_control_only_column
    ]
    platemaps_with_outer_wells = {
        platemap
        for platemap, outer in zip(wells.platemap, in_control_only_column, strict=True)
        if outer
    }
    last_row, last_column = plate_format.n_rows - 1, plate_format.n_columns - 1
    positions = list(zip(wells.row, wells.column, strict=True))

    def grade(
        group_of_each_well: Sequence[Hashable], compared: list[bool] = every_well
    ) -> Identifiability:
        """Grade a grouping of the wells, over every well unless told otherwise."""
        return _grade(wells, group_of_each_well, compared)

    def grade_each_platemap(
        group_of_each_well: Sequence[Hashable], compared: list[bool] = every_well
    ) -> Identifiability:
        """Grade a grouping on each platemap that takes part; keep the weakest."""
        grades = [
            grade(
                group_of_each_well,
                [
                    keep and name == platemap
                    for keep, name in zip(compared, wells.platemap, strict=True)
                ],
            )
            for platemap in dict.fromkeys(
                name
                for keep, name in zip(compared, wells.platemap, strict=True)
                if keep
            )
        ]
        if not grades:
            return Identifiability.NOT_IDENTIFIABLE
        return min(grades, key=_STRENGTH)

    return {
        "control_column_offset": grade_each_platemap(
            wells.column, in_control_only_column
        ),
        # a platemap without outer wells has nothing to correct, so it does not
        # take part in the grade
        "control_interior_offset": (
            grade_each_platemap(
                outer_or_interior,
                [platemap in platemaps_with_outer_wells for platemap in wells.platemap],
            )
            if control_only_columns and compound_columns
            else Identifiability.NOT_IDENTIFIABLE
        ),
        # the tilt corrects controls by row only, so its columns are those of the
        # compound wells
        "tilt": weaker(grade(wells.row), grade(wells.column, is_compound)),
        "row_parity": grade([row % 2 for row in wells.row]),
        "column_parity": grade([column % 2 for column in wells.column]),
        "edge": grade(
            [
                row in (0, last_row) or column in (0, last_column)
                for row, column in positions
            ]
        ),
        "row_effect": grade(wells.row),
        "column_effect": grade(wells.column),
        "quadrant": grade(
            [
                (row < plate_format.n_rows / 2, column < plate_format.n_columns / 2)
                for row, column in positions
            ]
        ),
        "local_spatial": grade(positions),
    }


def _assumption(grade: Identifiability) -> str:
    """Return what a grade relies on, in words."""
    if grade is Identifiability.BY_DESIGN:
        return SAME_BIOLOGY
    if grade is Identifiability.UNDER_ASSUMPTION:
        return COMPOUNDS_PLACED_INDEPENDENTLY
    return ""


def grade_position_effect_identifiability(
    experiment: Experiment,
    kind_by_well: dict[tuple[str, str], str] | None = None,
    *,
    technical_artifact_column: str = "Metadata_Technical_Artifact",
    identifiability_column: str = "Metadata_Identifiability",
    assumption_column: str = "Metadata_Assumption",
) -> pd.DataFrame:
    """Grade every position effect of an experiment.

    The rules are described at the top of this module.

    Parameters
    ----------
    experiment : cytodxrx.experiment.Experiment
        The plate format and the design table of the experiment.
    kind_by_well : dict, optional
        The kind of cells of each well, keyed on platemap name and canonical well
        name, from `biology_by_well`; by default every well is of one kind.
    technical_artifact_column : str, optional
        The name of the returned column of technical artifact names.
    identifiability_column : str, optional
        The name of the returned column of grades.
    assumption_column : str, optional
        The name of the returned column of assumptions.

    Returns
    -------
    pandas.DataFrame
        One row per technical artifact, in the order of `POSITION_EFFECTS`, with
        the columns:

        - ``technical_artifact_column``: the name, such as ``edge``.
        - ``identifiability_column``: ``by_design``, ``under_assumption`` or
          ``not_identifiable``.
        - ``assumption_column``: what the grade relies on; empty for
          ``not_identifiable``.
    """
    wells = _wells_in_use(experiment, kind_by_well or {})
    grades = _grade_all(wells, experiment.plate_format)
    return pd.DataFrame(
        [
            {
                technical_artifact_column: artifact,
                identifiability_column: grades[artifact].value,
                assumption_column: _assumption(grades[artifact]),
            }
            for artifact in POSITION_EFFECTS
        ]
    )


def weakest_grade_by_artifact(
    identifiability: pd.DataFrame,
    technical_artifact_column: str = "Metadata_Technical_Artifact",
    identifiability_column: str = "Metadata_Identifiability",
) -> dict[str, Identifiability]:
    """Return the weakest grade of each technical artifact over the plate layouts.

    An artifact is corrected for the whole experiment, so its grade is that of the
    plate layout that separates it worst.

    Parameters
    ----------
    identifiability : pandas.DataFrame
        The output of `grade_position_effect_identifiability`.
    technical_artifact_column : str, optional
        The column of technical artifact names.
    identifiability_column : str, optional
        The column of grades.

    Returns
    -------
    dict of str to Identifiability
        The weakest grade of each technical artifact, in the order of the table.
    """
    weakest: dict[str, Identifiability] = {}
    for artifact, grade_text in identifiability[
        [technical_artifact_column, identifiability_column]
    ].itertuples(index=False):
        grade = Identifiability(grade_text)
        weakest[artifact] = weaker(weakest.get(artifact, grade), grade)
    return weakest


def _is_well_position(values: pd.Series, canonical_wells: pd.Series) -> bool:
    """Say whether a column only repeats the row or the column of each well."""
    present = values.notna()
    if not present.any():
        return False
    text = values[present].astype(str).str.strip()
    wells = canonical_wells[present]
    row_labels = wells.str.rstrip("0123456789")
    column_numbers = wells.str[len("A") :].str.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    same_row = (text.str.upper() == row_labels).all()
    same_column = (text.str.lstrip("0") == column_numbers.str.lstrip("0")).all()
    same_well = (text.map(canonical_well_name) == wells).all()
    return bool(same_row or same_column or same_well)


def find_control_well_differences(
    platemaps: Mapping[str, pd.DataFrame],
    well_column: str,
    control_wells_by_platemap: Mapping[str, set[str]],
    ignored_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Find platemap columns whose values differ between the control wells.

    A grade of ``by_design`` assumes that all control wells hold the same biology.
    A platemap column that takes more than one value among the control wells, such
    as a cell type, suggests that they do not.
    CytoDxRx does not model such differences; it reports them.

    Parameters
    ----------
    platemaps : mapping of str to pandas.DataFrame
        The platemaps by name, with every column as read from the files.
    well_column : str
        The well name column of the platemaps.
    control_wells_by_platemap : mapping of str to set of str
        The canonical names (such as ``A01``) of the control wells of each platemap,
        from the design table.
    ignored_columns : tuple of str, optional
        Columns not to compare, for example the well, compound and role columns,
        or columns such as a volume that differ for technical reasons.
        Columns that only repeat the row, the column or the name of each well are
        always skipped.

    Returns
    -------
    pandas.DataFrame
        One row per platemap and differing column, with the columns
        ``Metadata_Platemap``, ``platemap_column`` and ``control_values`` (the
        distinct values among the control wells, sorted, as text).
        The table has no rows when every column is constant among the controls.
    """
    rows = []
    for name, platemap in platemaps.items():
        control_wells = control_wells_by_platemap.get(name, set())
        if not control_wells:
            continue
        canonical_wells = platemap[well_column].map(canonical_well_name)
        controls = platemap[canonical_wells.isin(control_wells)]
        for column in platemap.columns:
            if column == well_column or column in ignored_columns:
                continue
            if _is_well_position(platemap[column], canonical_wells):
                continue
            values = sorted({str(value) for value in controls[column].dropna()})
            missing = controls[column].isna().any()
            if len(values) + int(missing and bool(values)) >= _GROUPS_TO_COMPARE:
                shown = values + (["<blank>"] if missing else [])
                rows.append(
                    {
                        "Metadata_Platemap": name,
                        "platemap_column": column,
                        "control_values": ", ".join(shown),
                    }
                )
    return pd.DataFrame(
        rows, columns=["Metadata_Platemap", "platemap_column", "control_values"]
    )


def control_wells_by_platemap(experiment: Experiment) -> dict[str, set[str]]:
    """Return the control wells of each platemap of an experiment.

    Parameters
    ----------
    experiment : cytodxrx.experiment.Experiment
        The plate format and the design table of the experiment.

    Returns
    -------
    dict of str to set of str
        The canonical well names of the control wells, by platemap name.
    """
    design = experiment.design
    controls = design[design[ROLE] == Role.CONTROL.value]
    return {
        name: set(wells[WELL])
        for name, wells in controls.groupby("Metadata_Platemap", sort=False)
    }


def biology_by_well(
    platemaps: Mapping[str, pd.DataFrame],
    well_column: str,
    biology_columns: list[str],
) -> dict[tuple[str, str], str]:
    """Give every well a kind: its values in the platemap columns of biology.

    Parameters
    ----------
    platemaps : mapping of str to pandas.DataFrame
        The platemaps by name, with every column as read from the files.
    well_column : str
        The well name column of the platemaps.
    biology_columns : list of str
        The columns that record biology, such as the ``platemap_column`` values of
        `find_control_well_differences`.

    Returns
    -------
    dict of (str, str) to str
        The kind of each well, keyed on platemap name and canonical well name,
        such as ``cell_type=failing``; empty when there are no biology columns.
    """
    if not biology_columns:
        return {}
    kinds = {}
    for name, platemap in platemaps.items():
        present = [column for column in biology_columns if column in platemap.columns]
        for _, row in platemap.iterrows():
            kinds[(name, canonical_well_name(row[well_column]))] = "; ".join(
                f"{column}={'<blank>' if pd.isna(row[column]) else row[column]}"
                for column in present
            )
    return kinds
