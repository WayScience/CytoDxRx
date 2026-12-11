"""Permutation tests shared by the detectors of the corrections.

Every detector asks whether a grouping of wells, such as their column, explains
more of the profiles than the same grouping shuffled.
Shuffles stay inside blocks (such as plates) so that block-to-block differences
cannot make a grouping look important.
"""

import numpy as np

from cytodxrx.correction import Evidence, permutation_evidence
from cytodxrx.decision_rules import N_PERMUTATIONS, RANDOM_SEED


def _between_group_share(
    centered: list[np.ndarray], labels: list[np.ndarray], n_groups: int
) -> float:
    """Return the mean over features of the between-group share of the variance."""
    between = 0.0
    total = 0.0
    for values, group in zip(centered, labels, strict=True):
        indicator = np.zeros((len(group), n_groups))
        indicator[np.arange(len(group)), group] = 1.0
        counts = indicator.sum(axis=0)
        sums = indicator.T @ values
        present = counts > 0
        between = between + (sums[present] ** 2 / counts[present, None]).sum(axis=0)
        total = total + (values**2).sum(axis=0)
    usable = total > 0
    if not usable.any():
        return 0.0
    return float(np.mean(between[usable] / total[usable]))


def between_group_share_test(  # noqa: PLR0913 - two keyword-only test settings
    values: np.ndarray,
    group: np.ndarray,
    block: np.ndarray,
    description: str,
    *,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = RANDOM_SEED,
) -> Evidence:
    """Test whether groups of wells differ, shuffling the groups within blocks.

    The statistic is the share of the variance of each feature (within blocks)
    that lies between the groups, averaged over the features: 0 when the groups
    have the same means, 1 when the wells of a group are identical.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, only the wells to compare.
    group : numpy.ndarray
        The group of each well, any hashable labels.
    block : numpy.ndarray
        The block of each well, such as its plate; groups are compared within
        blocks, and shuffled within blocks.
    description : str
        What the statistic measures.
    n_permutations : int, optional
        The number of shuffles.
    seed : int, optional
        The seed of the random number generator.

    Returns
    -------
    cytodxrx.correction.Evidence
        The permutation test.
    """
    group_codes = np.unique(group, return_inverse=True)[1]
    n_groups = int(group_codes.max()) + 1 if len(group_codes) else 0
    blocks = [np.where(block == b)[0] for b in dict.fromkeys(block)]
    blocks = [index for index in blocks if len(set(group_codes[index])) > 1]
    if not blocks:
        return Evidence.untested("no block holds two groups to compare")
    centered = [values[i] - values[i].mean(axis=0) for i in blocks]
    labels = [group_codes[i] for i in blocks]
    observed = _between_group_share(centered, labels, n_groups)
    rng = np.random.default_rng(seed)
    null = np.array(
        [
            _between_group_share(
                centered, [rng.permutation(label) for label in labels], n_groups
            )
            for _ in range(n_permutations)
        ]
    )
    return permutation_evidence(observed, null, description)
