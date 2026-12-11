"""Checks of the assumption that compounds are placed independently of position.

A grade of ``under_assumption`` relies on compounds being placed on the plate
independently of what they do.
Two things can break it, and each has a check:

- **Library order.** Compounds are often dispensed in the order of their
  identifiers, so a compound's position follows its identifier, and compounds
  that were registered together (and are often alike) sit together.
  `check_identifier_order_against_position` correlates the rank of the identifier
  with the position of the well.
- **Labels.** When compounds have labels, such as a pathway or a mechanism of
  action, `check_labels_against_position` tests whether a label goes with a row or
  a column.

Neither check can show that placement is independent; they can only find
evidence against it.
"""

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from cytodxrx.design import COLUMN, COMPOUND, PLATE, ROLE, ROW, Role
from cytodxrx.plate import PlateFormat, row_index
from cytodxrx.plate_layout import find_plate_layouts

_DIGITS = re.compile(r"(\d+)")


def _natural_key(identifier: str) -> tuple:
    """Sort key that orders ``X-9`` before ``X-10``."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in _DIGITS.split(identifier)
        if part
    )


def _compound_wells_of_first_plates(experiment_design: pd.DataFrame) -> pd.DataFrame:
    """Return the compound wells of one plate per layout, with the layout number."""
    plate_layouts = find_plate_layouts(experiment_design, "plate_layout")
    first_plates = plate_layouts.drop_duplicates("plate_layout")
    layout_by_plate = first_plates.set_index(PLATE)["plate_layout"]
    wells = experiment_design[
        experiment_design[PLATE].isin(layout_by_plate.index)
        & (experiment_design[ROLE] == Role.COMPOUND.value)
    ]
    return wells.assign(plate_layout=wells[PLATE].map(layout_by_plate))


def check_identifier_order_against_position(
    experiment_design: pd.DataFrame,
    plate_format: PlateFormat,
    plate_layout_column: str = "Metadata_Plate_Layout",
) -> pd.DataFrame:
    """Correlate the order of compound identifiers with well positions.

    For each plate layout, the compound wells are ranked by their identifier in
    natural order (so ``X-9`` comes before ``X-10``) and by their position, row by
    row (``A01``, ``A02``, ...) and column by column (``A01``, ``B01``, ...).
    The Spearman correlation between the two ranks is near 0 when compounds were
    placed independently of their identifiers.

    Parameters
    ----------
    experiment_design : pandas.DataFrame
        One row per well of every plate, as built by
        `cytodxrx.design.build_experiment_design`.
    plate_format : cytodxrx.plate.PlateFormat
        The format of the plates.
    plate_layout_column : str, optional
        The name of the returned column of plate layout numbers.

    Returns
    -------
    pandas.DataFrame
        One row per plate layout with at least three compound wells, with the
        columns ``plate_layout_column``, ``compound_wells``, ``rho_row_by_row``,
        ``p_row_by_row``, ``rho_column_by_column`` and ``p_column_by_column``
        (two-sided p-values of the Spearman correlation).
    """
    wells = _compound_wells_of_first_plates(experiment_design)
    rows = []
    for layout_number, layout_wells in wells.groupby("plate_layout", sort=True):
        if len(layout_wells) < 3:  # noqa: PLR2004 - a correlation needs three wells
            continue
        identifier_rank = (
            layout_wells[COMPOUND]
            .map(_natural_key)
            .rank(method="average")
            .to_numpy(dtype=float)
        )
        row_numbers = np.array([row_index(label) for label in layout_wells[ROW]])
        column_numbers = layout_wells[COLUMN].to_numpy() - 1
        row_by_row = row_numbers * plate_format.n_columns + column_numbers
        column_by_column = column_numbers * plate_format.n_rows + row_numbers
        rho_rows, p_rows = stats.spearmanr(identifier_rank, row_by_row)
        rho_columns, p_columns = stats.spearmanr(identifier_rank, column_by_column)
        rows.append(
            {
                plate_layout_column: int(layout_number),
                "compound_wells": len(layout_wells),
                "rho_row_by_row": float(rho_rows),
                "p_row_by_row": float(p_rows),
                "rho_column_by_column": float(rho_columns),
                "p_column_by_column": float(p_columns),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            plate_layout_column,
            "compound_wells",
            "rho_row_by_row",
            "p_row_by_row",
            "rho_column_by_column",
            "p_column_by_column",
        ],
    )


def _association(label_codes: np.ndarray, position_codes: np.ndarray) -> float:
    """Return the chi-square statistic of a table of labels by positions."""
    n_labels = int(label_codes.max()) + 1
    n_positions = int(position_codes.max()) + 1
    table = np.bincount(
        label_codes * n_positions + position_codes, minlength=n_labels * n_positions
    ).reshape(n_labels, n_positions)
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0) / table.sum()
    present = expected > 0
    return float(((table - expected)[present] ** 2 / expected[present]).sum())


def check_labels_against_position(
    experiment_design: pd.DataFrame,
    label_by_compound: Mapping[str, str],
    n_permutations: int = 999,
    seed: int = 0,
) -> pd.DataFrame:
    """Test whether compound labels go with the row or the column of a well.

    The statistic is the chi-square statistic of the table of labels by rows (or
    by columns), over the compound wells of one plate per plate layout.
    Its null distribution comes from shuffling the labels among the compound wells
    of each plate layout, which keeps how often each label occurs in each layout.
    Compounds without a label are left out.

    Parameters
    ----------
    experiment_design : pandas.DataFrame
        One row per well of every plate, as built by
        `cytodxrx.design.build_experiment_design`.
    label_by_compound : mapping of str to str
        The label of each compound, such as its pathway.
    n_permutations : int, optional
        The number of shuffles.
    seed : int, optional
        The seed of the random number generator.

    Returns
    -------
    pandas.DataFrame
        Two rows, ``row`` and ``column`` in the ``position`` column, with the
        columns ``labelled_wells``, ``labels``, ``statistic``, ``null_mean`` and
        ``p_value``.
        The p-value is ``(1 + shuffles at least as large) / (1 + n_permutations)``.
        With fewer than two labels or two positions the statistic is 0 and the
        p-value 1.
    """
    wells = _compound_wells_of_first_plates(experiment_design)
    labels = wells[COMPOUND].map(label_by_compound)
    labelled = wells[labels.notna()].assign(label=labels[labels.notna()])
    rng = np.random.default_rng(seed)
    layout_indexes = list(labelled.groupby("plate_layout").indices.values())
    label_values = pd.factorize(labelled["label"])[0]
    results = []
    for position_name, positions in (
        ("row", pd.factorize(labelled[ROW])[0]),
        ("column", pd.factorize(labelled[COLUMN])[0]),
    ):
        if len(set(label_values)) < 2 or len(set(positions)) < 2:  # noqa: PLR2004
            results.append(
                {
                    "position": position_name,
                    "labelled_wells": len(labelled),
                    "labels": len(set(label_values)),
                    "statistic": 0.0,
                    "null_mean": 0.0,
                    "p_value": 1.0,
                }
            )
            continue
        observed = _association(label_values, positions)
        null = np.empty(n_permutations)
        for draw in range(n_permutations):
            shuffled = label_values.copy()
            for index in layout_indexes:
                shuffled[index] = rng.permutation(shuffled[index])
            null[draw] = _association(shuffled, positions)
        results.append(
            {
                "position": position_name,
                "labelled_wells": len(labelled),
                "labels": len(set(label_values)),
                "statistic": observed,
                "null_mean": float(null.mean()),
                "p_value": float(
                    (1 + (null >= observed - 1e-12).sum()) / (1 + n_permutations)
                ),
            }
        )
    return pd.DataFrame(results)


def labels_from_platemaps(
    platemaps: Mapping[str, pd.DataFrame],
    compound_column: str,
    label_column: str,
) -> dict[str, str]:
    """Read a label for each compound from a column of the platemaps.

    Parameters
    ----------
    platemaps : mapping of str to pandas.DataFrame
        The platemaps, as read by `cytodxrx.design.read_platemaps`.
    compound_column : str
        The compound column of the platemaps.
    label_column : str
        The column that holds the label, such as a pathway.

    Returns
    -------
    dict of str to str
        The label of every compound that has one.
        A compound with two different labels is left out.
    """
    pairs = pd.concat(
        [
            platemap[[compound_column, label_column]]
            for platemap in platemaps.values()
            if label_column in platemap.columns
        ],
        ignore_index=True,
    ).dropna()
    pairs = pairs.drop_duplicates()
    consistent = pairs.groupby(compound_column)[label_column].nunique() == 1
    pairs = pairs[pairs[compound_column].map(consistent)]
    return dict(zip(pairs[compound_column], pairs[label_column], strict=True))
