"""Whether each position effect can be separated from biology in a design.

Each plate layout gets one grade for each technical artifact that depends on well
position.
The grade says whether the artifact can be told apart from **biology**.
It does not say whether two artifacts can be told apart from each other.

Most artifacts are a difference between groups of wells, for example the outer
ring against the interior.
Only groups with a well in use (compound or control) are compared:

- **not identifiable**: fewer than two groups are in use.
- **by design**: every group in use has a control well.
  This assumes that all control wells hold the same biology;
  `find_control_well_differences` reports platemap columns that say otherwise.
- **under an assumption**: some group in use has only compound wells.
  This assumes that compounds are placed independently of position;
  `cytodxrx.compound_placement` tests that where it can.

The groups are:

========================== ==================================================
technical artifact         groups
========================== ==================================================
``tilt``                   the rows, and the columns; the weaker grade of the
                           two
``row_parity``             odd rows and even rows
``column_parity``          odd columns and even columns
``edge``                   the outer ring and the interior
``row_effect``             the rows
``column_effect``          the columns
``quadrant``               the four quadrants
``local_spatial``          the single well positions
========================== ==================================================

Two artifacts compare columns that hold controls, and follow their own rules:

- ``control_column_offset`` (the control columns differ from each other) is by
  design when controls sit in two or more columns, and not identifiable otherwise.
- ``control_interior_offset`` (the control columns differ from the interior of the
  plate) is by design when controls also sit in a column that holds compounds,
  under an assumption when the controls sit only in columns without compounds
  (most compounds are assumed to have no effect, so the interior compound wells
  stand in for controls), and not identifiable when there are no controls or no
  compounds.

Cell count is not graded here, because it does not depend on the design alone.
"""

from collections.abc import Hashable, Mapping
from enum import StrEnum

import pandas as pd

from cytodxrx.design import COLUMN, PLATE, ROLE, ROW, WELL, Role
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat, row_index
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

CONTROLS_HOLD_THE_SAME_BIOLOGY = "control wells hold the same biology"
COMPOUNDS_PLACED_INDEPENDENTLY = "compounds are placed independently of position"
MOST_COMPOUNDS_HAVE_NO_EFFECT = (
    "most compounds have no effect, so interior compound wells stand in for controls"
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


def _grade_groups(
    group_of_each_well: list[Hashable], is_control_well: list[bool]
) -> Identifiability:
    """Grade a comparison between groups of the wells in use."""
    groups_in_use = set(group_of_each_well)
    if len(groups_in_use) < _GROUPS_TO_COMPARE:
        return Identifiability.NOT_IDENTIFIABLE
    groups_with_a_control = {
        group
        for group, is_control in zip(group_of_each_well, is_control_well, strict=True)
        if is_control
    }
    if groups_in_use == groups_with_a_control:
        return Identifiability.BY_DESIGN
    return Identifiability.UNDER_ASSUMPTION


def _grade_control_columns(
    column_of_each_well: list[int], is_control_well: list[bool]
) -> tuple[Identifiability, Identifiability]:
    """Grade the control-column offset and the control-to-interior offset."""
    control_columns = {
        column
        for column, is_control in zip(column_of_each_well, is_control_well, strict=True)
        if is_control
    }
    compound_columns = {
        column
        for column, is_control in zip(column_of_each_well, is_control_well, strict=True)
        if not is_control
    }
    between_control_columns = (
        Identifiability.BY_DESIGN
        if len(control_columns) >= _GROUPS_TO_COMPARE
        else Identifiability.NOT_IDENTIFIABLE
    )
    control_only_columns = control_columns - compound_columns
    if not control_columns or not compound_columns:
        against_interior = Identifiability.NOT_IDENTIFIABLE
    elif control_columns & compound_columns and control_only_columns:
        against_interior = Identifiability.BY_DESIGN
    elif control_only_columns:
        against_interior = Identifiability.UNDER_ASSUMPTION
    else:
        against_interior = Identifiability.NOT_IDENTIFIABLE
    return between_control_columns, against_interior


def _grade_one_plate(
    plate_wells: pd.DataFrame, plate_format: PlateFormat
) -> dict[str, Identifiability]:
    """Grade every position effect for the design of one plate."""
    wells_in_use = plate_wells[plate_wells[ROLE] != Role.EMPTY.value]
    rows = [row_index(label) for label in wells_in_use[ROW]]
    columns = [column - 1 for column in wells_in_use[COLUMN]]
    positions = list(zip(rows, columns, strict=True))
    is_control_well = list(wells_in_use[ROLE] == Role.CONTROL.value)

    def grade(group_of_each_well: list[Hashable]) -> Identifiability:
        return _grade_groups(group_of_each_well, is_control_well)

    last_row = plate_format.n_rows - 1
    last_column = plate_format.n_columns - 1
    control_column_offset, control_interior_offset = _grade_control_columns(
        columns, is_control_well
    )
    return {
        "control_column_offset": control_column_offset,
        "control_interior_offset": control_interior_offset,
        "tilt": weaker(grade(rows), grade(columns)),
        "row_parity": grade([row % 2 for row in rows]),
        "column_parity": grade([column % 2 for column in columns]),
        "edge": grade(
            [
                row in (0, last_row) or column in (0, last_column)
                for row, column in positions
            ]
        ),
        "row_effect": grade(rows),
        "column_effect": grade(columns),
        "quadrant": grade(
            [
                (
                    row < plate_format.n_rows / 2,
                    column < plate_format.n_columns / 2,
                )
                for row, column in positions
            ]
        ),
        "local_spatial": grade(positions),
    }


def _assumption(technical_artifact: str, grade: Identifiability) -> str:
    """Return what a grade relies on, in words."""
    if grade is Identifiability.NOT_IDENTIFIABLE:
        return ""
    if grade is Identifiability.BY_DESIGN:
        return CONTROLS_HOLD_THE_SAME_BIOLOGY
    if technical_artifact == "control_interior_offset":
        return MOST_COMPOUNDS_HAVE_NO_EFFECT
    return COMPOUNDS_PLACED_INDEPENDENTLY


def grade_position_effect_identifiability(
    experiment: Experiment,
    plate_layout_column: str = "Metadata_Plate_Layout",
    technical_artifact_column: str = "Metadata_Technical_Artifact",
    identifiability_column: str = "Metadata_Identifiability",
    assumption_column: str = "Metadata_Assumption",
) -> pd.DataFrame:
    """Grade every position effect for every plate layout of an experiment.

    The rules are described at the top of this module.

    Parameters
    ----------
    experiment : cytodxrx.experiment.Experiment
        The plate format and the design table of the experiment.
    plate_layout_column : str, optional
        The name of the returned column of plate layout numbers.
    technical_artifact_column : str, optional
        The name of the returned column of technical artifact names.
    identifiability_column : str, optional
        The name of the returned column of grades.
    assumption_column : str, optional
        The name of the returned column of assumptions.

    Returns
    -------
    pandas.DataFrame
        One row per plate layout and technical artifact, in the order of
        `POSITION_EFFECTS`, with the columns:

        - ``plate_layout_column``: the number from
          `cytodxrx.plate_layout.find_plate_layouts`.
        - ``technical_artifact_column``: the name, such as ``edge``.
        - ``identifiability_column``: ``by_design``, ``under_assumption`` or
          ``not_identifiable``.
        - ``assumption_column``: what the grade relies on; empty for
          ``not_identifiable``.
    """
    plate_layouts = find_plate_layouts(experiment.design, plate_layout_column)
    # Plates of one layout have the same roles, so the first one stands for all.
    first_plates = plate_layouts.drop_duplicates(plate_layout_column)
    graded_rows = []
    for plate_name, layout_number in first_plates[
        [PLATE, plate_layout_column]
    ].itertuples(index=False):
        plate_wells = experiment.design[experiment.design[PLATE] == plate_name]
        grades = _grade_one_plate(plate_wells, experiment.plate_format)
        graded_rows.extend(
            {
                plate_layout_column: layout_number,
                technical_artifact_column: technical_artifact,
                identifiability_column: grades[technical_artifact].value,
                assumption_column: _assumption(
                    technical_artifact, grades[technical_artifact]
                ),
            }
            for technical_artifact in POSITION_EFFECTS
        )
    return pd.DataFrame(graded_rows)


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
        canonical_wells = platemap[well_column].map(_canonical_well_name)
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
    same_well = (text.map(_canonical_well_name) == wells).all()
    return bool(same_row or same_column or same_well)


def _canonical_well_name(well: object) -> str:
    """Return ``A01`` for ``a1`` or ``A01``; other text is returned unchanged."""
    text = str(well).strip()
    letters = text.rstrip("0123456789")
    digits = text[len(letters) :]
    if letters.isalpha() and digits.isdigit():
        return f"{letters.upper()}{int(digits):02d}"
    return text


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
