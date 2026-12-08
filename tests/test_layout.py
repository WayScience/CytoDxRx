"""Tests for layouts and replicate structure."""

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
from cytodxrx.layout import (
    LAYOUT,
    LAYOUTS,
    PLATES,
    POSITIONS,
    WELLS,
    find_layouts,
    replicate_structure,
)

BARCODES = BarcodeColumns("plate", "map")
COLUMNS = PlatemapColumns("well", "compound", solvent="solvent")
SHAPE = (1, 3)


def _platemap(compounds: list[str | None], solvent: str = "DMSO") -> pd.DataFrame:
    """A platemap of one row of wells; None is a well with only solvent."""
    return pd.DataFrame(
        {
            "well": [f"A{i + 1:02d}" for i in range(len(compounds))],
            "compound": compounds,
            "solvent": solvent,
        }
    )


def _design(plates: dict[str, str], platemaps: dict[str, pd.DataFrame]) -> pd.DataFrame:
    barcodes = pd.DataFrame(list(plates.items()), columns=["plate", "map"])
    return build_experiment_design(barcodes, platemaps, SHAPE, BARCODES, COLUMNS)


def _layout_of(design: pd.DataFrame) -> dict[str, int]:
    table = find_layouts(design)
    return dict(zip(table[PLATE], table[LAYOUT], strict=True))


def test_layouts_follow_the_contents_and_not_the_platemap_name() -> None:
    design = _design(
        {"P1": "first", "P2": "other", "P3": "same_as_first"},
        {
            "first": _platemap(["x", "y", None]),
            "other": _platemap(["y", "x", None]),
            "same_as_first": _platemap(["x", "y", None], solvent="water"),
        },
    )
    assert _layout_of(design) == {"P1": 1, "P2": 2, "P3": 1}


def test_a_control_and_an_empty_well_are_different_arrangements() -> None:
    design = _design(
        {"P1": "control", "P2": "empty"},
        {"control": _platemap(["x", None]), "empty": _platemap(["x"])},
    )
    assert _layout_of(design) == {"P1": 1, "P2": 2}


def test_layouts_do_not_depend_on_the_order_of_the_rows() -> None:
    design = _design({"P1": "m", "P2": "m"}, {"m": _platemap(["x", "y", None])})
    shuffled = design.sample(frac=1, random_state=0)
    assert _layout_of(shuffled) == {"P1": 1, "P2": 1}


def test_replicate_structure_counts_each_compound() -> None:
    # fixed: the same well on two replicate plates.
    # moved: a different well in each of two layouts.
    # twice: two wells of one plate.
    design = _design(
        {"P1": "a", "P2": "a", "P3": "b"},
        {
            "a": _platemap(["fixed", "moved", None]),
            "b": _platemap(["moved", "twice", "twice"]),
        },
    )
    expected = pd.DataFrame(
        {
            COMPOUND: ["fixed", "moved", "twice"],
            WELLS: [2, 3, 2],
            PLATES: [2, 3, 1],
            LAYOUTS: [1, 2, 1],
            POSITIONS: [1, 2, 2],
        }
    )
    pd.testing.assert_frame_equal(
        replicate_structure(design), expected, check_dtype=False
    )


def test_controls_are_not_compounds() -> None:
    design = _design({"P1": "m"}, {"m": _platemap([None, None, None])})
    table = replicate_structure(design)
    assert table.empty
    assert list(table.columns) == [COMPOUND, WELLS, PLATES, LAYOUTS, POSITIONS]


arrangements = st.lists(st.sampled_from(["x", "y", None]), min_size=3, max_size=3)


@settings(deadline=None, max_examples=50)
@given(st.lists(arrangements, min_size=1, max_size=4))
def test_plates_share_a_layout_exactly_when_their_wells_match(
    plates: list[list[str | None]],
) -> None:
    design = _design(
        {f"P{i}": f"m{i}" for i in range(len(plates))},
        {f"m{i}": _platemap(compounds) for i, compounds in enumerate(plates)},
    )
    layouts = find_layouts(design)[LAYOUT].tolist()
    for i, first in enumerate(plates):
        for j, second in enumerate(plates):
            assert (layouts[i] == layouts[j]) == (first == second)
