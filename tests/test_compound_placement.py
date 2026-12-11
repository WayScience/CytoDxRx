"""Tests for the checks of compound placement.

Expected values are worked out by hand in the comments.
"""

from pathlib import Path

import pandas as pd
import pytest

from cytodxrx.compound_placement import (
    check_identifier_order_against_position,
    check_labels_against_position,
    labels_from_platemaps,
)
from cytodxrx.design import (
    BarcodeColumns,
    PlatemapColumns,
    build_experiment_design,
    read_platemaps,
)
from cytodxrx.plate import PlateFormat

CARDIAC = Path(__file__).parent / "data" / "cardiac"


def _design(compound_by_well: dict[str, str], shape: tuple[int, int]) -> pd.DataFrame:
    platemap = pd.DataFrame(
        {"well": list(compound_by_well), "compound": list(compound_by_well.values())}
    )
    return build_experiment_design(
        pd.DataFrame({"plate": ["P1", "P2"], "map": ["m", "m"]}),
        {"m": platemap},
        shape,
        BarcodeColumns("plate", "map"),
        PlatemapColumns("well", "compound"),
    )


def test_identifiers_in_natural_order_along_the_rows() -> None:
    # Natural order is X-1, X-2, X-9, X-10 (ranks 1 to 4), placed row by row, so the
    # row-by-row correlation is 1. Column by column the positions rank 1, 3, 2, 4,
    # so the differences are 0, 1, -1, 0 and rho = 1 - 6 * 2 / (4 * 15) = 0.8.
    design = _design({"A01": "X-1", "A02": "X-2", "B01": "X-9", "B02": "X-10"}, (2, 2))
    result = check_identifier_order_against_position(design, PlateFormat(2, 2))
    assert result["Metadata_Plate_Layout"].tolist() == [1]
    assert result["compound_wells"].tolist() == [4]
    assert result["rho_row_by_row"].tolist() == pytest.approx([1.0])
    assert result["rho_column_by_column"].tolist() == pytest.approx([0.8])


def test_identifiers_in_reverse_order() -> None:
    design = _design({"A01": "X-3", "A02": "X-2", "A03": "X-1"}, (1, 3))
    result = check_identifier_order_against_position(design, PlateFormat(1, 3))
    assert result["rho_row_by_row"].tolist() == pytest.approx([-1.0])


def test_too_few_compounds_are_not_checked() -> None:
    design = _design({"A01": "X-1", "A02": "X-2"}, (1, 2))
    assert check_identifier_order_against_position(design, PlateFormat(1, 2)).empty


def test_labels_that_follow_the_rows() -> None:
    # Label a fills row A and label b row B on a 2 x 3 plate. The table of labels by
    # rows is [[3, 0], [0, 3]] with 1.5 expected in each cell, so the statistic is
    # 4 * 1.5**2 / 1.5 = 6. A shuffle separates the labels by row in 2 of the
    # C(6, 3) = 20 ways, so the p-value is close to 0.1. By columns every cell is 1,
    # so the statistic is 0 and the p-value 1.
    compound_by_well = {
        f"{row}{column:02d}": f"{row}{column}" for row in "AB" for column in (1, 2, 3)
    }
    design = _design(compound_by_well, (2, 3))
    labels = {
        compound: "a" if compound[0] == "A" else "b"
        for compound in compound_by_well.values()
    }
    result = check_labels_against_position(design, labels, n_permutations=1999)
    by_position = result.set_index("position")
    assert by_position.loc["row", "statistic"] == pytest.approx(6.0)
    assert 0.07 < by_position.loc["row", "p_value"] < 0.13
    assert by_position.loc["column", "statistic"] == pytest.approx(0.0)
    assert by_position.loc["column", "p_value"] == 1.0
    assert by_position.loc["row", "labelled_wells"] == 6


def test_one_label_cannot_be_tested() -> None:
    design = _design({"A01": "x", "A02": "y"}, (1, 2))
    result = check_labels_against_position(design, {"x": "a", "y": "a"})
    assert result["p_value"].tolist() == [1.0, 1.0]


def test_cardiac_pathways_are_read_from_the_platemap() -> None:
    # The cardiac platemap has 52 compound wells with a pathway, one compound each;
    # B03 holds UCD-0159256 (Apoptosis) and B04 UCD-0001766 (Angiogenesis).
    _, platemaps = read_platemaps(
        CARDIAC / "barcode_platemap.csv",
        CARDIAC,
        BarcodeColumns("plate_barcode", "platemap_file"),
    )
    labels = labels_from_platemaps(platemaps, "treatment", "Pathway")
    assert len(labels) == 52
    assert labels["UCD-0159256"] == "Apoptosis"
    assert labels["UCD-0001766"] == "Angiogenesis"
    assert "DMSO" not in labels


def test_a_compound_with_two_labels_is_left_out() -> None:
    platemap = pd.DataFrame({"compound": ["x", "x", "y"], "label": ["a", "b", "c"]})
    assert labels_from_platemaps({"m": platemap}, "compound", "label") == {"y": "c"}
