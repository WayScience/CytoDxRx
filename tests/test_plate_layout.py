"""Tests for plate layouts and compound replicate counts."""

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from cytodxrx.design import (
    COMPOUND,
    PLATE,
    BarcodeColumns,
    PlatemapColumns,
    build_experiment_design,
)
from cytodxrx.plate_layout import count_compound_replicates, find_plate_layouts

BARCODE_COLUMNS = BarcodeColumns("plate", "map")
PLATEMAP_COLUMNS = PlatemapColumns("well", "compound", solvent="solvent")
PLATE_SHAPE = (1, 3)
COUNT_COLUMNS = [
    "Metadata_Well_Count",
    "Metadata_Plate_Count",
    "Metadata_Plate_Layout_Count",
    "Metadata_Well_Position_Count",
]


def _one_row_platemap(
    compounds: list[str | None], solvent: str = "DMSO"
) -> pd.DataFrame:
    """A platemap of one plate row; None is a well that holds only solvent."""
    return pd.DataFrame(
        {
            "well": [f"A{column + 1:02d}" for column in range(len(compounds))],
            "compound": compounds,
            "solvent": solvent,
        }
    )


def _experiment_design(
    platemap_name_by_plate: dict[str, str], platemaps: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Build the design from a platemap name for each plate and the platemaps."""
    barcode_table = pd.DataFrame(
        list(platemap_name_by_plate.items()), columns=["plate", "map"]
    )
    return build_experiment_design(
        barcode_table, platemaps, PLATE_SHAPE, BARCODE_COLUMNS, PLATEMAP_COLUMNS
    )


def _layout_number_by_plate(design: pd.DataFrame) -> dict[str, int]:
    """Return the plate layout number of each plate, by plate name."""
    plate_layouts = find_plate_layouts(design)
    return dict(
        zip(plate_layouts[PLATE], plate_layouts["Metadata_Plate_Layout"], strict=True)
    )


def test_plate_layouts_follow_the_contents_and_not_the_platemap_name() -> None:
    design = _experiment_design(
        {"P1": "first", "P2": "other", "P3": "same_as_first"},
        {
            "first": _one_row_platemap(["x", "y", None]),
            "other": _one_row_platemap(["y", "x", None]),
            "same_as_first": _one_row_platemap(["x", "y", None], solvent="water"),
        },
    )
    assert _layout_number_by_plate(design) == {"P1": 1, "P2": 2, "P3": 1}


def test_a_control_and_an_empty_well_are_different_arrangements() -> None:
    design = _experiment_design(
        {"P1": "control", "P2": "empty"},
        {"control": _one_row_platemap(["x", None]), "empty": _one_row_platemap(["x"])},
    )
    assert _layout_number_by_plate(design) == {"P1": 1, "P2": 2}


def test_plate_layouts_do_not_depend_on_the_order_of_the_rows() -> None:
    design = _experiment_design(
        {"P1": "m", "P2": "m"}, {"m": _one_row_platemap(["x", "y", None])}
    )
    shuffled_design = design.sample(frac=1, random_state=0)
    assert _layout_number_by_plate(shuffled_design) == {"P1": 1, "P2": 1}


def test_replicates_are_counted_for_each_compound() -> None:
    # fixed: the same well on two replicate plates.
    # moved: a different well position in each of two plate layouts.
    # twice: two wells of one plate.
    design = _experiment_design(
        {"P1": "a", "P2": "a", "P3": "b"},
        {
            "a": _one_row_platemap(["fixed", "moved", None]),
            "b": _one_row_platemap(["moved", "twice", "twice"]),
        },
    )
    expected = pd.DataFrame(
        {
            COMPOUND: ["fixed", "moved", "twice"],
            "Metadata_Well_Count": [2, 3, 2],
            "Metadata_Plate_Count": [2, 3, 1],
            "Metadata_Plate_Layout_Count": [1, 2, 1],
            "Metadata_Well_Position_Count": [1, 2, 2],
        }
    )
    pd.testing.assert_frame_equal(
        count_compound_replicates(design), expected, check_dtype=False
    )


def test_controls_are_not_compounds() -> None:
    design = _experiment_design(
        {"P1": "m"}, {"m": _one_row_platemap([None, None, None])}
    )
    replicate_counts = count_compound_replicates(design)
    assert replicate_counts.empty
    assert list(replicate_counts.columns) == [COMPOUND, *COUNT_COLUMNS]


def test_the_returned_columns_can_be_named() -> None:
    design = _experiment_design({"P1": "m"}, {"m": _one_row_platemap(["x"])})
    plate_layouts = find_plate_layouts(design, plate_layout_column="layout")
    assert list(plate_layouts.columns) == [PLATE, "layout"]
    replicate_counts = count_compound_replicates(
        design,
        well_count_column="wells",
        plate_count_column="plates",
        plate_layout_count_column="layouts",
        well_position_count_column="positions",
    )
    assert replicate_counts.to_dict("records") == [
        {COMPOUND: "x", "wells": 1, "plates": 1, "layouts": 1, "positions": 1}
    ]


arrangements = st.lists(st.sampled_from(["x", "y", None]), min_size=3, max_size=3)


@settings(deadline=None, max_examples=50)
@given(st.lists(arrangements, min_size=1, max_size=4))
def test_plates_share_a_plate_layout_exactly_when_their_wells_match(
    compounds_by_plate: list[list[str | None]],
) -> None:
    design = _experiment_design(
        {f"P{index}": f"m{index}" for index in range(len(compounds_by_plate))},
        {
            f"m{index}": _one_row_platemap(compounds)
            for index, compounds in enumerate(compounds_by_plate)
        },
    )
    layout_numbers = find_plate_layouts(design)["Metadata_Plate_Layout"].tolist()
    plates = list(zip(compounds_by_plate, layout_numbers, strict=True))
    for first_compounds, first_layout in plates:
        for second_compounds, second_layout in plates:
            same_layout = first_layout == second_layout
            assert same_layout == (first_compounds == second_compounds)
