"""Tests for the identifiability grades of position effects.

The expected grades are worked out by hand from the rules in the module.
"""

import pandas as pd
import pytest
from conftest import CARDIAC, build_experiment
from hypothesis import given, settings
from hypothesis import strategies as st

from cytodxrx.design import BarcodeColumns, PlatemapColumns, read_platemaps
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat
from cytodxrx.position_effect_identifiability import (
    POSITION_EFFECTS,
    Identifiability,
    biology_by_well,
    control_wells_by_platemap,
    find_control_well_differences,
    grade_position_effect_identifiability,
    weakest_grade_by_artifact,
)

BY_DESIGN = "by_design"
UNDER_ASSUMPTION = "under_assumption"
NOT_IDENTIFIABLE = "not_identifiable"
PLATE = PlateFormat(n_rows=4, n_columns=6)
CARDIAC_PLATEMAP = "Target_Selective_Library_Screen_Plate_1_with_pathways"


def _experiment(*role_by_well_per_layout: dict[str, str]) -> Experiment:
    """An experiment with one plate per layout; unlisted wells are empty.

    Compound wells get a compound named after the layout and the well, so each
    layout holds its own compounds at its own positions.
    """
    platemaps = {
        f"m{layout}": pd.DataFrame(
            {
                "well": list(role_by_well),
                "compound": [
                    f"compound_{layout}_{well}" if role == "compound" else None
                    for well, role in role_by_well.items()
                ],
                "role": list(role_by_well.values()),
            }
        )
        for layout, role_by_well in enumerate(role_by_well_per_layout)
    }
    return build_experiment(
        platemaps,
        {f"P{layout}": name for layout, name in enumerate(platemaps)},
        PLATE,
        PlatemapColumns("well", "compound", role="role"),
    )


def _grades(*role_by_well_per_layout: dict[str, str]) -> dict[str, str]:
    """The grade of each technical artifact."""
    table = grade_position_effect_identifiability(_experiment(*role_by_well_per_layout))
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


def test_one_layout_ties_every_compound_to_its_position() -> None:
    # Worked out by hand, 4 x 6 plate, controls in columns 2 and 6, one compound per
    # other well, one plate layout. The same control sits in both control columns,
    # in every row, on the outer ring (column 6) and inside (column 2), and in every
    # quadrant: those comparisons are by design. Each compound sits at one position
    # in the only layout, so any comparison that needs the compound wells (columns
    # 1, 3, 4, 5, odd columns, single positions, the tilt's columns) is confounded
    # with the compounds. The control columns can never be compared with the
    # compound columns without the compound-versus-control biology.
    assert _grades(_full_plate({2, 6})) == {
        "control_column_offset": BY_DESIGN,
        "control_interior_offset": NOT_IDENTIFIABLE,
        "tilt": NOT_IDENTIFIABLE,
        "row_parity": BY_DESIGN,
        "column_parity": NOT_IDENTIFIABLE,
        "edge": BY_DESIGN,
        "row_effect": BY_DESIGN,
        "column_effect": NOT_IDENTIFIABLE,
        "quadrant": BY_DESIGN,
        "local_spatial": NOT_IDENTIFIABLE,
    }


def test_compounds_that_move_between_layouts_allow_their_columns() -> None:
    # A second layout with other compounds at the compound positions: which compound
    # sits where now changes between layouts, so the compound columns can be
    # compared under the assumption of independent placement. The control columns
    # still cannot be compared with the compound columns: the control always sits
    # there and the compounds never do.
    grades = _grades(_full_plate({2, 6}), _full_plate({2, 6}))
    assert grades["tilt"] == UNDER_ASSUMPTION
    assert grades["column_parity"] == UNDER_ASSUMPTION
    assert grades["column_effect"] == NOT_IDENTIFIABLE
    assert grades["local_spatial"] == NOT_IDENTIFIABLE
    assert grades["control_interior_offset"] == NOT_IDENTIFIABLE
    assert grades["row_effect"] == BY_DESIGN


def _with_control(roles: dict[str, str], well: str) -> dict[str, str]:
    return {**roles, well: "control"}


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        # one control column: no second control column to line it up with
        (_full_plate({2}), {"control_column_offset": NOT_IDENTIFIABLE}),
        # column 3 also holds the control, so the control column and the compound
        # columns share it: the control-to-interior offset is by design
        (
            _with_control(_full_plate({2}), "A03"),
            {"control_interior_offset": BY_DESIGN},
        ),
        # no controls and one layout: nothing can be compared without compounds
        (_full_plate(set()), dict.fromkeys(POSITION_EFFECTS, NOT_IDENTIFIABLE)),
        # only controls: everything by design except what needs compounds
        (
            _full_plate(set(range(1, 7))),
            {
                **dict.fromkeys(POSITION_EFFECTS, BY_DESIGN),
                "control_interior_offset": NOT_IDENTIFIABLE,
                "tilt": NOT_IDENTIFIABLE,
            },
        ),
        # a single well: nothing to compare
        ({"B02": "compound"}, dict.fromkeys(POSITION_EFFECTS, NOT_IDENTIFIABLE)),
    ],
    ids=[
        "one control column",
        "control among compounds",
        "no controls",
        "only controls",
        "single well",
    ],
)
def test_small_designs(roles: dict[str, str], expected: dict[str, str]) -> None:
    grades = _grades(roles)
    assert {artifact: grades[artifact] for artifact in expected} == expected


def test_the_table_states_the_assumption_of_each_grade() -> None:
    table = grade_position_effect_identifiability(
        _experiment(_full_plate({2, 6}), _full_plate({2, 6}))
    )
    assert list(table["Metadata_Technical_Artifact"]) == list(POSITION_EFFECTS)
    assumption = dict(
        zip(
            table["Metadata_Technical_Artifact"],
            table["Metadata_Assumption"],
            strict=True,
        )
    )
    assert assumption["row_effect"].startswith("the same control or compound")
    assert assumption["tilt"].startswith("compounds are placed independently")
    assert assumption["column_effect"] == ""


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
def test_adding_controls_of_a_kind_already_present_never_lowers_a_grade(
    roles: list[str], wells_to_fill: set[int]
) -> None:
    before = dict(zip(PLATE.wells(), roles, strict=True))
    if "control" not in roles:
        before[PLATE.wells()[0]] = "control"
    after = {
        well: "control" if index in wells_to_fill and role == "empty" else role
        for index, (well, role) in enumerate(before.items())
    }
    rank = [NOT_IDENTIFIABLE, UNDER_ASSUMPTION, BY_DESIGN].index
    grades_after = _grades(after)
    for artifact, grade_before in _grades(before).items():
        assert rank(grades_after[artifact]) >= rank(grade_before)


def _validation_like_design() -> tuple[Experiment, dict[str, pd.DataFrame]]:
    """One plate laid out like the cardiac validation plates, rows B to G.

    Failing DMSO in columns 2, 4 and 10, nonfailing DMSO in 3, 9 and 11, and three
    compounds on failing cells in columns 5 to 8, each filling two rows.
    """
    kind_of_column = {
        2: "failing",
        4: "failing",
        10: "failing",
        3: "nonfailing",
        9: "nonfailing",
        11: "nonfailing",
    }
    rows = []
    for row in "BCDEFG":
        for column in range(2, 12):
            is_dmso = column in kind_of_column
            rows.append(
                {
                    "well": f"{row}{column:02d}",
                    "treatment": "DMSO" if is_dmso else f"K{'BCDEFG'.index(row) // 2}",
                    "cell_type": kind_of_column.get(column, "failing"),
                }
            )
    platemaps = {"m": pd.DataFrame(rows)}
    experiment = build_experiment(
        platemaps,
        {"P1": "m"},
        96,
        PlatemapColumns("well", "treatment", control_values=("DMSO",)),
    )
    return experiment, platemaps


def _grades_with_kinds(experiment: Experiment, kinds: dict) -> dict[str, str]:
    table = grade_position_effect_identifiability(experiment, kinds)
    return dict(
        zip(
            table["Metadata_Technical_Artifact"],
            table["Metadata_Identifiability"],
            strict=True,
        )
    )


def test_biology_that_follows_the_columns_blocks_column_corrections() -> None:
    # Worked out by hand on the validation-like plate; the cell type is biology.
    # - The control columns hold two cell types, so they cannot be lined up, and
    #   neither can be compared with the compound columns: not identifiable.
    # - Failing DMSO sits in every row and every quadrant: by design.
    # - Each compound spans columns 5 to 8, so the tilt's columns (those of the
    #   compound wells) are compared by design, and so are odd and even columns
    #   (a compound sits in both).
    # - The three blocks of columns hold different biology on every plate, so the
    #   column effect over all columns, and single positions, are not identifiable.
    # - No well is on the outer ring: not identifiable.
    experiment, platemaps = _validation_like_design()
    differences = find_control_well_differences(
        platemaps, "well", control_wells_by_platemap(experiment), ("treatment",)
    )
    assert differences["platemap_column"].tolist() == ["cell_type"]
    kinds = biology_by_well(platemaps, "well", ["cell_type"])
    assert kinds[("m", "B02")] == "cell_type=failing"
    assert _grades_with_kinds(experiment, kinds) == {
        "control_column_offset": NOT_IDENTIFIABLE,
        "control_interior_offset": NOT_IDENTIFIABLE,
        "tilt": BY_DESIGN,
        "row_parity": BY_DESIGN,
        "column_parity": BY_DESIGN,
        "edge": NOT_IDENTIFIABLE,
        "row_effect": BY_DESIGN,
        "column_effect": NOT_IDENTIFIABLE,
        "quadrant": BY_DESIGN,
        "local_spatial": NOT_IDENTIFIABLE,
    }


def test_without_the_cell_type_the_control_columns_look_alike() -> None:
    # Graded as if all DMSO wells held the same cells, the control columns could be
    # lined up: naming the biology is what prevents removing it.
    experiment, _ = _validation_like_design()
    grades = _grades_with_kinds(experiment, {})
    assert grades["control_column_offset"] == BY_DESIGN
    assert grades["control_interior_offset"] == NOT_IDENTIFIABLE


def _two_platemaps_with_cell_types(
    first: dict[str, str], second: dict[str, str]
) -> tuple[Experiment, dict]:
    """Two layouts on a 4 x 6 plate: DMSO in columns 1 and 6, compounds between.

    ``first`` and ``second`` give the cell type of the DMSO in columns 1 and 6;
    compounds are on healthy cells and move between the layouts.
    """
    platemaps = {}
    for layout, cell_type_of_column in enumerate((first, second)):
        rows = []
        for row in "ABCD":
            for column in range(1, 7):
                is_dmso = column in (1, 6)
                rows.append(
                    {
                        "well": f"{row}{column:02d}",
                        "treatment": "DMSO"
                        if is_dmso
                        else f"K{(ord(row) + column + layout) % 8}",
                        "cell_type": cell_type_of_column[column]
                        if is_dmso
                        else "healthy",
                    }
                )
        platemaps[f"m{layout}"] = pd.DataFrame(rows)
    experiment = build_experiment(
        platemaps,
        {"P0": "m0", "P1": "m1"},
        PLATE,
        PlatemapColumns("well", "treatment", control_values=("DMSO",)),
    )
    return experiment, biology_by_well(platemaps, "well", ["cell_type"])


@pytest.mark.parametrize("reverse", [False, True], ids=["in order", "reversed"])
def test_control_columns_are_graded_on_every_platemap(reverse: bool) -> None:
    # Platemap m0 has healthy DMSO in column 1 and failing DMSO in column 6, so its
    # columns cannot be lined up; m1 has healthy DMSO in both. The offset is fitted
    # plate by plate, so m1 cannot vouch for m0: not identifiable, in either order.
    split = {1: "healthy", 6: "failing"}
    shared = {1: "healthy", 6: "healthy"}
    experiment, kinds = _two_platemaps_with_cell_types(
        *((shared, split) if reverse else (split, shared))
    )
    grades = _grades_with_kinds(experiment, kinds)
    assert grades["control_column_offset"] == NOT_IDENTIFIABLE


def test_control_columns_shared_on_every_platemap_are_by_design() -> None:
    shared = {1: "healthy", 6: "healthy"}
    experiment, kinds = _two_platemaps_with_cell_types(shared, shared)
    assert _grades_with_kinds(experiment, kinds)["control_column_offset"] == BY_DESIGN


def test_a_platemap_without_outer_wells_does_not_block_the_interior_offset() -> None:
    # Platemap m0 has DMSO in its outer columns 1 and 6 and among its compounds;
    # platemap m1 leaves columns 1 and 6 empty, so it has nothing to correct and
    # takes no part in the grade: m0's shared DMSO makes it by design.
    platemaps = {}
    for name, outer in (("m0", True), ("m1", False)):
        rows = []
        for row in "ABCD":
            for column in range(1, 7):
                if column in (1, 6) and not outer:
                    continue
                is_dmso = column in (1, 6) or (column == 3 and row in "AC")
                rows.append(
                    {
                        "well": f"{row}{column:02d}",
                        "treatment": "DMSO" if is_dmso else f"K{name}{row}{column}",
                    }
                )
        platemaps[name] = pd.DataFrame(rows)
    experiment = build_experiment(
        platemaps,
        {"P0": "m0", "P1": "m1"},
        PLATE,
        PlatemapColumns("well", "treatment", control_values=("DMSO",)),
    )
    assert _grades_with_kinds(experiment, {})["control_interior_offset"] == BY_DESIGN
