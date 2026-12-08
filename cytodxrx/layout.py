"""Layouts and replicate structure.

A layout is a set of plates with the same arrangement: every well has the same
role and the same compound.
Where the replicates of a compound sit decides whether the compound can be
separated from its position.
"""

import pandas as pd

from cytodxrx.design import COMPOUND, PLATE, ROLE, WELL, Role

LAYOUT = "Metadata_Layout"
WELLS = "Metadata_Wells"
PLATES = "Metadata_Plates"
LAYOUTS = "Metadata_Layouts"
POSITIONS = "Metadata_Positions"


def find_layouts(design: pd.DataFrame) -> pd.DataFrame:
    """Group the plates that share an arrangement.

    Parameters
    ----------
    design : pandas.DataFrame
        The design table; see `cytodxrx.design.build_experiment_design`.

    Returns
    -------
    pandas.DataFrame
        One row per plate, in the order of the design, with ``Metadata_Plate``
        and ``Metadata_Layout``.
        Layouts are numbered from 1 in the order they first appear.
        The names of the platemaps and the solvents are not compared.
    """
    contents = design[[PLATE, WELL, ROLE, COMPOUND]].fillna({COMPOUND: ""})
    numbers: dict[frozenset, int] = {}
    rows = []
    for plate, wells in contents.groupby(PLATE, sort=False):
        arrangement = frozenset(
            zip(wells[WELL], wells[ROLE], wells[COMPOUND], strict=True)
        )
        rows.append((plate, numbers.setdefault(arrangement, len(numbers) + 1)))
    return pd.DataFrame(rows, columns=[PLATE, LAYOUT])


def replicate_structure(design: pd.DataFrame) -> pd.DataFrame:
    """Count where the replicates of each compound sit.

    Parameters
    ----------
    design : pandas.DataFrame
        The design table; see `cytodxrx.design.build_experiment_design`.

    Returns
    -------
    pandas.DataFrame
        One row per compound, sorted by compound, with ``Metadata_Compound`` and
        the number of its wells (``Metadata_Wells``), of plates it is on
        (``Metadata_Plates``), of layouts it is in (``Metadata_Layouts``) and of
        distinct well names it occupies (``Metadata_Positions``).
        A compound with one position never leaves it, so its effect cannot be
        told from the effect of that position by its own wells.
        Control and empty wells are not counted.
    """
    layouts = find_layouts(design).set_index(PLATE)[LAYOUT]
    wells = design[design[ROLE] == Role.COMPOUND.value]
    wells = wells.assign(**{LAYOUT: wells[PLATE].map(layouts)})
    return (
        wells.groupby(COMPOUND)
        .agg(
            **{
                WELLS: (WELL, "size"),
                PLATES: (PLATE, "nunique"),
                LAYOUTS: (LAYOUT, "nunique"),
                POSITIONS: (WELL, "nunique"),
            }
        )
        .reset_index()
    )
