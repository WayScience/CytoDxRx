"""Plate layouts, and where the replicates of each compound sit on them.

Two terms are used here:

- A **plate layout** is a set of plates with the same arrangement: every well
  position holds the same role and the same compound.
- A **well position** is a well name such as ``A01``, whichever plate it is on.

A compound that only ever sits at one well position cannot be separated from the
effect of that position by looking at its own wells.
"""

import pandas as pd

from cytodxrx.design import COMPOUND, PLATE, ROLE, WELL, Role

PLATE_LAYOUT = "Metadata_Plate_Layout"
WELL_COUNT = "Metadata_Well_Count"
PLATE_COUNT = "Metadata_Plate_Count"
PLATE_LAYOUT_COUNT = "Metadata_Plate_Layout_Count"
WELL_POSITION_COUNT = "Metadata_Well_Position_Count"


def find_plate_layouts(experiment_design: pd.DataFrame) -> pd.DataFrame:
    """Assign a plate layout number to every plate.

    Two plates get the same number when each of their well positions holds the
    same role (compound, control or empty) and the same compound.
    Platemap names, solvents and the order of the rows are not compared.

    Parameters
    ----------
    experiment_design : pandas.DataFrame
        One row per well of every plate, as built by
        `cytodxrx.design.build_experiment_design`.
        The columns used are ``Metadata_Plate``, ``Metadata_Well``,
        ``Metadata_Role`` and ``Metadata_Compound``.

    Returns
    -------
    pandas.DataFrame
        One row per plate, in the order that plates appear in
        ``experiment_design``, with the columns:

        - ``Metadata_Plate``: the plate name.
        - ``Metadata_Plate_Layout``: an integer. Layouts are numbered from 1 in
          the order they first appear.
    """
    well_contents = experiment_design[[PLATE, WELL, ROLE, COMPOUND]].fillna(
        {COMPOUND: ""}
    )
    layout_number_by_arrangement: dict[frozenset, int] = {}
    plate_layout_rows = []
    for plate_name, plate_wells in well_contents.groupby(PLATE, sort=False):
        arrangement = frozenset(
            zip(
                plate_wells[WELL],
                plate_wells[ROLE],
                plate_wells[COMPOUND],
                strict=True,
            )
        )
        next_layout_number = len(layout_number_by_arrangement) + 1
        layout_number = layout_number_by_arrangement.setdefault(
            arrangement, next_layout_number
        )
        plate_layout_rows.append((plate_name, layout_number))
    return pd.DataFrame(plate_layout_rows, columns=[PLATE, PLATE_LAYOUT])


def count_compound_replicates(experiment_design: pd.DataFrame) -> pd.DataFrame:
    """Count the wells, plates, plate layouts and well positions of each compound.

    Only wells with the compound role are counted; control and empty wells are
    left out.
    A compound is known by its identifier alone, so wells with one compound at
    several doses count together.

    Parameters
    ----------
    experiment_design : pandas.DataFrame
        One row per well of every plate, as built by
        `cytodxrx.design.build_experiment_design`.
        The columns used are ``Metadata_Plate``, ``Metadata_Well``,
        ``Metadata_Role`` and ``Metadata_Compound``.

    Returns
    -------
    pandas.DataFrame
        One row per compound, sorted by compound, with the columns:

        - ``Metadata_Compound``: the compound identifier.
        - ``Metadata_Well_Count``: wells that hold the compound, over all
          plates.
        - ``Metadata_Plate_Count``: plates that hold the compound.
        - ``Metadata_Plate_Layout_Count``: plate layouts that hold the compound.
        - ``Metadata_Well_Position_Count``: different well positions that hold
          the compound. A value of 1 means every replicate is at the same
          position.

        The table has no rows if the design has no compound wells.
    """
    layout_number_by_plate = find_plate_layouts(experiment_design).set_index(PLATE)[
        PLATE_LAYOUT
    ]
    is_compound_well = experiment_design[ROLE] == Role.COMPOUND.value
    compound_wells = experiment_design[is_compound_well]
    compound_wells = compound_wells.assign(
        **{PLATE_LAYOUT: compound_wells[PLATE].map(layout_number_by_plate)}
    )
    return (
        compound_wells.groupby(COMPOUND)
        .agg(
            **{
                WELL_COUNT: (WELL, "size"),
                PLATE_COUNT: (PLATE, "nunique"),
                PLATE_LAYOUT_COUNT: (PLATE_LAYOUT, "nunique"),
                WELL_POSITION_COUNT: (WELL, "nunique"),
            }
        )
        .reset_index()
    )
