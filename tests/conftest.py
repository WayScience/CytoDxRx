"""Fixtures and builders shared by the tests.

The real-data fixtures are small platemaps from three screens in ``tests/data``;
the builders make tiny designs whose expected results can be worked out by hand.
"""

from pathlib import Path

import pandas as pd
import pytest

from cytodxrx.design import (
    BarcodeColumns,
    PlatemapColumns,
    build_experiment_design,
)
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat, plate_format

DATA = Path(__file__).parent / "data"
SKNAS = DATA / "sknas"
CARDIAC = DATA / "cardiac"
SKNAS_BARCODE_COLUMNS = BarcodeColumns("Plate_Barcode", "File_Name")
SKNAS_PLATEMAP_COLUMNS = PlatemapColumns("Well_Position", "Batch_Id", solvent="Solvent")


def build_design(
    platemaps: dict[str, pd.DataFrame],
    platemap_by_plate: dict[str, str],
    shape: "tuple[int, int] | PlateFormat",
    columns: PlatemapColumns,
) -> pd.DataFrame:
    """Build a design table from platemaps and the platemap of each plate.

    Parameters
    ----------
    platemaps : dict of str to pandas.DataFrame
        The platemaps by name.
    platemap_by_plate : dict of str to str
        The platemap name of each plate.
    shape : tuple of int or PlateFormat
        The plate size.
    columns : PlatemapColumns
        The column names of the platemaps.

    Returns
    -------
    pandas.DataFrame
        The design table.
    """
    barcodes = pd.DataFrame(list(platemap_by_plate.items()), columns=["plate", "map"])
    return build_experiment_design(
        barcodes, platemaps, shape, BarcodeColumns("plate", "map"), columns
    )


def build_experiment(
    platemaps: dict[str, pd.DataFrame],
    platemap_by_plate: dict[str, str],
    shape: "tuple[int, int] | PlateFormat",
    columns: PlatemapColumns,
) -> Experiment:
    """Build an experiment; see `build_design`."""
    return Experiment(
        plate_format=plate_format(shape),
        design=build_design(platemaps, platemap_by_plate, shape, columns),
    )


@pytest.fixture
def sknas_experiment() -> Experiment:
    """One real SK-N-AS plate: controls in columns 2 and 24, compounds between."""
    return Experiment.from_files(
        SKNAS / "barcode_platemap.csv",
        SKNAS,
        384,
        SKNAS_BARCODE_COLUMNS,
        SKNAS_PLATEMAP_COLUMNS,
    )
