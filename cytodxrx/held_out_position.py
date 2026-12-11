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
The statistic is the correlation between the predicted and the observed profiles,
pooled over the positions and features of all held-out layouts:

``sum(predicted * observed) / sqrt(sum(predicted ** 2) * sum(observed ** 2))``

Its null distribution comes from shuffling which position's prediction goes with
which observed profile within each held-out layout, which keeps both sets of
profiles intact.
This follows the leave-one-out row classifier of the cardiac fibrosis analyses,
with layouts held out instead of plates, so that replicate plates of a layout
cannot leak their compounds into the prediction.
"""

import numpy as np

from cytodxrx.correction import Evidence, permutation_evidence
from cytodxrx.decision_rules import N_PERMUTATIONS, RANDOM_SEED

MIN_LAYOUTS = 2


def _row_plus_column_means(
    profiles: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    n_rows: int,
    n_columns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean profile of each row, and of each column after the row means."""
    n_features = profiles.shape[1]
    row_mean = np.zeros((n_rows, n_features))
    for k in np.unique(rows):
        row_mean[k] = profiles[rows == k].mean(axis=0)
    without_rows = profiles - row_mean[rows]
    column_mean = np.zeros((n_columns, n_features))
    for k in np.unique(columns):
        column_mean[k] = without_rows[columns == k].mean(axis=0)
    return row_mean, column_mean


def held_out_map_test(
    profiles: "CompoundProfiles",  # noqa: F821 - see cytodxrx.corrections.tilt
    n_rows: int,
    n_columns: int,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = RANDOM_SEED,
) -> Evidence:
    """Test whether maps learned on other layouts predict each held-out layout.

    Parameters
    ----------
    profiles : cytodxrx.corrections.tilt.CompoundProfiles
        Replicate-averaged compound profiles with their rows, columns (both
        zero-based) and layouts.
    n_rows, n_columns : int
        The size of the plate.
    n_permutations : int, optional
        The number of shuffles.
    seed : int, optional
        The seed of the random number generator.

    Returns
    -------
    cytodxrx.correction.Evidence
        The permutation test, or untested with fewer than two layouts.
    """
    layouts = list(dict.fromkeys(profiles.layouts))
    if len(layouts) < MIN_LAYOUTS:
        return Evidence.untested("needs compound wells in two plate layouts")
    centered = profiles.values.copy()
    for layout in layouts:
        members = profiles.layouts == layout
        centered[members] -= centered[members].mean(axis=0)
    cross_products = []
    numerator = 0.0
    predicted_energy = 0.0
    observed_energy = 0.0
    for layout in layouts:
        held_out = profiles.layouts == layout
        training = ~held_out
        row_mean, column_mean = _row_plus_column_means(
            centered[training],
            profiles.rows[training],
            profiles.columns[training],
            n_rows,
            n_columns,
        )
        predicted = (
            row_mean[profiles.rows[held_out]] + column_mean[profiles.columns[held_out]]
        )
        observed = centered[held_out]
        cross = predicted @ observed.T
        cross_products.append(cross)
        numerator += float(np.trace(cross))
        predicted_energy += float((predicted**2).sum())
        observed_energy += float((observed**2).sum())
    denominator = np.sqrt(predicted_energy * observed_energy)
    if denominator == 0:
        return Evidence.untested("the compound profiles do not vary")
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for draw in range(n_permutations):
        total = 0.0
        for cross in cross_products:
            order = rng.permutation(cross.shape[0])
            total += float(cross[order, np.arange(cross.shape[0])].sum())
        null[draw] = total / denominator
    return permutation_evidence(
        numerator / denominator,
        null,
        "correlation between each held-out plate layout's compound profiles and "
        "the row-plus-column map of the other layouts",
    )
