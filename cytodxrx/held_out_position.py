"""The held-out position statistic: whether a map learned elsewhere predicts a layout.

A position effect that is technical is shared by plates that hold different
compounds.
So a row-plus-column map learned on the compound profiles of all other plate
layouts should predict the compound profiles of a held-out layout, position by
position.
Compound effects do not carry over between layouts that hold different compounds,
so they cannot make the prediction work.

For each held-out layout ``L``, the map at a position is the mean profile of its
row plus the mean profile of its column, over the other layouts (each centered on
its feature means first).

Every feature counts equally: after centering, each feature is divided by its
root mean square over all compound profiles. Without this, a few features with a
large spread would carry the pooled statistic; in plate-scaled units, where each
plate is divided by its control MAD, a feature whose controls barely vary gets a
large spread, and on the cardiac fibrosis screen 10 of 2,227 features carried 61%
of the statistic and hid a tilt that the other features share.
The statistic is the correlation between the predicted and the observed profiles,
pooled over the positions and features of all held-out layouts:

``sum(predicted * observed) / sqrt(sum(predicted ** 2) * sum(observed ** 2))``

Two rules keep biology out of the prediction:

- profiles are formed within each layout (one per layout and well), so no
  training profile holds wells of the held-out layout;
- training profiles of compounds that the held-out layout also holds are left
  out, so a compound sitting in the same row in two layouts cannot predict
  itself.

Its null distribution comes from shuffling which position each profile sits at,
within each layout, and recomputing the whole statistic: every held-out
prediction is rebuilt from the shuffled training layouts. Shuffling the positions
of all layouts together keeps the dependence between folds (with two layouts,
each predicts the other), which shuffling each fold's predictions on its own
would break, making the null too narrow.
This follows the leave-one-out row classifier of the cardiac fibrosis analyses,
with layouts held out instead of plates, so that replicate plates of a layout
cannot leak their compounds into the prediction.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cytodxrx.correction import Evidence
from cytodxrx.decision_rules import N_PERMUTATIONS, RANDOM_SEED
from cytodxrx.group_statistics import center_within_groups
from cytodxrx.permutation_tests import permutation_evidence
from cytodxrx.position_map import CompoundProfiles

MIN_LAYOUTS = 2


def _group_means(profiles: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Return the mean profile of each group; a group without profiles gets 0.

    The sums are one matrix product with the groups' indicator matrix, which keeps
    the permutation null fast on profiles with thousands of features.
    """
    indicator = np.zeros((n_groups, len(groups)))
    indicator[groups, np.arange(len(groups))] = 1.0
    counts = indicator.sum(axis=1)
    return (indicator @ profiles) / np.maximum(counts, 1.0)[:, None]


def _row_plus_column_means(
    profiles: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    n_rows: int,
    n_columns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean profile of each row, and of each column after the rows.

    Rows and columns without profiles get a mean of 0, so they predict nothing.
    """
    row_mean = _group_means(profiles, rows, n_rows)
    column_mean = _group_means(profiles - row_mean[rows], columns, n_columns)
    return row_mean, column_mean


@dataclass(frozen=True)
class _Fold:
    """A held-out layout and the training profiles allowed to predict it.

    ``held_out`` and ``training`` index the profiles; ``observed`` and
    ``training_values`` are their values, each centered within its own layout and
    kind of cells after the exclusions, so nothing left out of the fold reaches
    its means.
    """

    held_out: np.ndarray
    training: np.ndarray
    observed: np.ndarray
    training_values: np.ndarray


def _statistic(
    rows: np.ndarray,
    columns: np.ndarray,
    folds: list[_Fold],
    plate_size: tuple[int, int],
) -> float:
    """Return the pooled correlation of the held-out predictions and profiles.

    ``rows`` and ``columns`` give each profile's position (shuffled for the null).
    Returns NaN when the predictions or profiles do not vary.
    """
    numerator = predicted_energy = observed_energy = 0.0
    for fold in folds:
        row_mean, column_mean = _row_plus_column_means(
            fold.training_values,
            rows[fold.training],
            columns[fold.training],
            *plate_size,
        )
        predicted = row_mean[rows[fold.held_out]] + column_mean[columns[fold.held_out]]
        predicted = predicted - predicted.mean(axis=0)
        numerator += float((predicted * fold.observed).sum())
        predicted_energy += float((predicted**2).sum())
        observed_energy += float((fold.observed**2).sum())
    denominator = np.sqrt(predicted_energy * observed_energy)
    return numerator / denominator if denominator > 0 else float("nan")


def held_out_map_test(
    profiles: CompoundProfiles,
    n_rows: int,
    n_columns: int,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = RANDOM_SEED,
) -> Evidence:
    """Test whether maps learned on other layouts predict each held-out layout.

    Parameters
    ----------
    profiles : cytodxrx.position_map.CompoundProfiles
        Compound profiles of one layout each, with their rows, columns (both
        zero-based), layouts and, when known, compounds.
    n_rows, n_columns : int
        The size of the plate.
    n_permutations : int, optional
        The number of shuffles.
    seed : int, optional
        The seed of the random number generator.

    Returns
    -------
    cytodxrx.correction.Evidence
        The permutation test; untested with fewer than two layouts, when no
        layout has training profiles left, or when the profiles do not vary.
    """
    layouts = list(dict.fromkeys(profiles.layouts))
    if len(layouts) < MIN_LAYOUTS:
        return Evidence.untested("needs compound wells in two plate layouts")
    # one group per layout and kind of cells: a group's overall level is neither a
    # position effect nor, between kinds, something to predict
    kinds = (
        profiles.kinds
        if profiles.kinds is not None
        else np.full(len(profiles.values), "", dtype=object)
    )
    group = (
        pd.DataFrame({"layout": profiles.layouts, "kind": kinds})
        .astype(str)
        .groupby(["layout", "kind"], sort=False)
        .ngroup()
        .to_numpy()
    )
    # every feature counts equally: unit root mean square after centering; a
    # feature that does not vary is left out
    centered = center_within_groups(profiles.values, group)
    spread = np.sqrt((centered**2).mean(axis=0))
    varies = spread > 0
    scaled = profiles.values[:, varies] / spread[varies]
    folds = []
    for layout in layouts:
        held_out = profiles.layouts == layout
        training = ~held_out
        if profiles.compounds is not None:
            # a compound of the held-out layout would carry its own effect into
            # the prediction of its position
            training &= ~np.isin(profiles.compounds, profiles.compounds[held_out])
        if not training.any():
            continue
        # center after the exclusions, so the left-out profiles do not shift the
        # means of the profiles that stay
        folds.append(
            _Fold(
                np.where(held_out)[0],
                np.where(training)[0],
                center_within_groups(scaled[held_out], group[held_out]),
                center_within_groups(scaled[training], group[training]),
            )
        )
    if not folds:
        return Evidence.untested(
            "every compound of each layout is also in the other layouts"
        )
    plate_size = (n_rows, n_columns)
    observed = _statistic(profiles.rows, profiles.columns, folds, plate_size)
    # Shuffle within each (layout, kind) stratum so heteroscedastic cell kinds
    # occupying different plate regions remain exchangeable under the null.
    members_of = {
        stratum: np.where(group == stratum)[0] for stratum in dict.fromkeys(group)
    }
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for draw in range(n_permutations):
        # move every profile to another position of its own layout, in all
        # layouts at once, and rebuild every prediction
        order = np.arange(len(profiles.values))
        for members in members_of.values():
            order[members] = rng.permutation(members)
        stat = _statistic(
            profiles.rows[order], profiles.columns[order], folds, plate_size
        )
        # A shuffled draw whose held-out predictions are constant has 0
        # correlation with the observed profiles (while NaN observed stays untested).
        null[draw] = 0.0 if np.isnan(stat) else stat
    return permutation_evidence(
        observed,
        null,
        "correlation between each held-out plate layout's compound profiles and "
        "the row-plus-column map of the other layouts",
    )
