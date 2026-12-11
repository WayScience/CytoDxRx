"""Tests for the identifiability grades of position effects.

The expected grades are worked out by hand from the rules in the module.
"""

from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from cytodxrx.design import (
    BarcodeColumns,
    PlatemapColumns,
    build_experiment_design,
    read_platemaps,
)
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat
from cytodxrx.position_effect_identifiability import (
    POSITION_EFFECTS,
    Identifiability,
    control_wells_by_platemap,
    find_control_well_differences,
    grade_position_effect_identifiability,
    weakest_grade_by_artifact,
)

BY_DESIGN = "by_design"
UNDER_ASSUMPTION = "under_assumption"
NOT_IDENTIFIABLE = "not_identifiable"
PLATE = PlateFormat(n_rows=4, n_columns=6)
CARDIAC = Path(__file__).parent / "data" / "cardiac"
CARDIAC_PLATEMAP = "Target_Selective_Library_Screen_Plate_1_with_pathways"


def _experiment(role_by_well: dict[str, str]) -> Experiment:
    """A one-plate experiment; wells that are not listed are empty."""
    platemap = pd.DataFrame(
        {
            "well": list(role_by_well),
            "compound": [
                f"compound_{well}" if role == "compound" else None
                for well, role in role_by_well.items()
            ],
            "role": list(role_by_well.values()),
        }
    )
    design = build_experiment_design(
        pd.DataFrame({"plate": ["P1"], "map": ["m"]}),
        {"m": platemap},
        PLATE,
        BarcodeColumns("plate", "map"),
        PlatemapColumns("well", "compound", role="role"),
    )
    return Experiment(plate_format=PLATE, design=design)


def _grades(role_by_well: dict[str, str]) -> dict[str, str]:
    """The grade of each technical artifact for a one-plate experiment."""
    table = grade_position_effect_identifiability(_experiment(role_by_well))
    return dict(
        zip(
            table["Metadata_Technical_Artifact"],
            table["Metadata_Identifiability"],
            strict=True,
        )
    )


def _full_plate(control_columns: set[int]) -> dict[str, str]:
    """Every well in use: controls in the given columns, compounds elsewhere."""
    return {
        PLATE.name(row, column): (
            "control" if column + 1 in control_columns else "compound"
        )
        for row in range(PLATE.n_rows)
        for column in range(PLATE.n_columns)
    }


def test_controls_in_columns_two_and_six() -> None:
    # Controls reach every row, both halves of the plate, the outer ring (column 6)
    # and the interior (column 2). Both control columns are even-numbered, and no
    # column holds both controls and compounds.
    assert _grades(_full_plate({2, 6})) == {
        "control_column_offset": BY_DESIGN,
        "control_interior_offset": UNDER_ASSUMPTION,
        "tilt": UNDER_ASSUMPTION,
        "row_parity": BY_DESIGN,
        "column_parity": UNDER_ASSUMPTION,
        "edge": BY_DESIGN,
        "row_effect": BY_DESIGN,
        "column_effect": UNDER_ASSUMPTION,
        "quadrant": BY_DESIGN,
        "local_spatial": UNDER_ASSUMPTION,
    }


def test_a_single_control_column_has_no_other_to_compare_with() -> None:
    grades = _grades(_full_plate({2}))
    assert grades["control_column_offset"] == NOT_IDENTIFIABLE
    assert grades["control_interior_offset"] == UNDER_ASSUMPTION


def test_controls_among_compounds_compare_control_columns_by_design() -> None:
    roles = _full_plate({2})
    roles["A03"] = "control"  # column 3 now holds a control and compounds
    assert _grades(roles)["control_interior_offset"] == BY_DESIGN


def test_without_controls_every_grade_rests_on_an_assumption() -> None:
    grades = _grades(_full_plate(set()))
    assert grades.pop("control_column_offset") == NOT_IDENTIFIABLE
    assert grades.pop("control_interior_offset") == NOT_IDENTIFIABLE
    assert set(grades.values()) == {UNDER_ASSUMPTION}


def test_a_plate_of_controls_has_no_interior_compounds() -> None:
    grades = _grades(_full_plate(set(range(1, 7))))
    assert grades.pop("control_interior_offset") == NOT_IDENTIFIABLE
    assert set(grades.values()) == {BY_DESIGN}


def test_a_single_well_has_nothing_to_compare() -> None:
    assert set(_grades({"B02": "compound"}).values()) == {NOT_IDENTIFIABLE}


def test_the_table_states_the_assumption_of_each_grade() -> None:
    table = grade_position_effect_identifiability(_experiment(_full_plate({2, 6})))
    assert list(table["Metadata_Technical_Artifact"]) == list(POSITION_EFFECTS)
    assert set(table["Metadata_Plate_Layout"]) == {1}
    assumption = dict(
        zip(
            table["Metadata_Technical_Artifact"],
            table["Metadata_Assumption"],
            strict=True,
        )
    )
    assert assumption["row_effect"] == "control wells hold the same biology"
    assert assumption["tilt"] == "compounds are placed independently of position"
    assert assumption["control_interior_offset"].startswith("most compounds have")


def test_the_weakest_grade_over_plate_layouts_is_kept() -> None:
    table = pd.DataFrame(
        {
            "Metadata_Technical_Artifact": ["edge", "edge", "tilt"],
            "Metadata_Identifiability": [BY_DESIGN, UNDER_ASSUMPTION, BY_DESIGN],
        }
    )
    assert weakest_grade_by_artifact(table) == {
        "edge": Identifiability.UNDER_ASSUMPTION,
        "tilt": Identifiability.BY_DESIGN,
    }


def test_the_grades_are_the_three_of_the_correction_plan() -> None:
    assert [grade.value for grade in Identifiability] == [
        NOT_IDENTIFIABLE,
        UNDER_ASSUMPTION,
        BY_DESIGN,
    ]


def test_cardiac_controls_differ_in_cell_type() -> None:
    # In the cardiac platemap the DMSO wells of row B hold healthy cells from heart 7
    # and those of row E failing cells from heart 25 (read from the CSV file).
    # WellRow, WellCol and well_position only repeat the position and are skipped.
    barcode_columns = BarcodeColumns("plate_barcode", "platemap_file")
    platemap_columns = PlatemapColumns(
        "well_position", "treatment", control_values=("DMSO",)
    )
    experiment = Experiment.from_files(
        CARDIAC / "barcode_platemap.csv", CARDIAC, 96, barcode_columns, platemap_columns
    )
    _, platemaps = read_platemaps(
        CARDIAC / "barcode_platemap.csv", CARDIAC, barcode_columns
    )
    differences = find_control_well_differences(
        platemaps,
        "well_position",
        control_wells_by_platemap(experiment),
        ignored_columns=("treatment",),
    )
    assert differences.to_dict("records") == [
        {
            "Metadata_Platemap": CARDIAC_PLATEMAP,
            "platemap_column": column,
            "control_values": values,
        }
        for column, values in [
            ("heart_number", "25, 7"),
            ("cell_type", "failing, healthy"),
            ("heart_failure_type", "dilated_cardiomyopathy, <blank>"),
        ]
    ]


def test_identical_controls_have_no_differences() -> None:
    platemap = pd.DataFrame(
        {"well": ["A1", "A2", "B1"], "cells": ["x", "x", "y"], "dose": ["1", "1", "2"]}
    )
    differences = find_control_well_differences(
        {"m": platemap}, "well", {"m": {"A01", "A02"}}
    )
    assert differences.empty
    assert list(differences.columns) == [
        "Metadata_Platemap",
        "platemap_column",
        "control_values",
    ]


wells = st.lists(
    st.sampled_from(["compound", "control", "empty"]),
    min_size=PLATE.n_wells,
    max_size=PLATE.n_wells,
)


@settings(deadline=None, max_examples=100)
@given(wells, st.sets(st.integers(0, PLATE.n_wells - 1)))
def test_turning_empty_wells_into_controls_never_lowers_a_grade(
    roles: list[str], wells_to_fill: set[int]
) -> None:
    before = dict(zip(PLATE.wells(), roles, strict=True))
    after = {
        well: "control" if index in wells_to_fill and role == "empty" else role
        for index, (well, role) in enumerate(before.items())
    }
    rank = [NOT_IDENTIFIABLE, UNDER_ASSUMPTION, BY_DESIGN].index
    grades_after = _grades(after)
    for artifact, grade_before in _grades(before).items():
        assert rank(grades_after[artifact]) >= rank(grade_before)
