"""A check that a correction keeps biology: how alike pairs of wells are.

A position correction should make wells that share only a position less alike,
and leave wells that share a compound as alike as they were. So the check
compares three kinds of pairs of compound wells, before and after correcting:

- **replicates at other positions**: the same compound in wells at different
  positions. What they share is the compound, so a correction that keeps
  biology keeps them alike (or makes them more alike, once the position effects
  that differ between their positions are gone).
- **replicates at the same position**: the same compound at the same position
  on different plates. They share the compound and the position effect, so a
  correction makes them a little less alike.
- **other compounds at the same position**: different compounds at the same
  position on different plates. What they share is the position effect, so a
  correction makes them less alike, towards 0.

Pairs are compared only within one kind of cells. How alike two wells are is the
Pearson correlation of their profiles, after each feature is standardized over
the wells in use and each plate is centered, as in the report's drawings.
"""

import numpy as np
import pandas as pd

from cytodxrx.correction import CorrectionContext
from cytodxrx.group_statistics import center_within_groups

PAIR_KINDS = (
    "replicates at other positions",
    "replicates at the same position",
    "other compounds at the same position",
)
MAX_PAIRS = 200_000
"""At most this many pairs of each kind are kept, drawn at random, to bound time."""


def _unit_rows(values: np.ndarray) -> np.ndarray:
    """Center each row and scale it to unit length, so dot products are correlations."""
    centered = values - values.mean(axis=1, keepdims=True)
    length = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, length, out=np.zeros_like(centered), where=length > 0)


def _pairs_within(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return every pair of rows (first, second) that share a group label."""
    firsts, seconds = [], []
    for members in pd.Series(np.arange(len(groups))).groupby(groups).indices.values():
        if len(members) < 2:  # noqa: PLR2004 - a pair needs two wells
            continue
        first, second = np.triu_indices(len(members), k=1)
        firsts.append(members[first])
        seconds.append(members[second])
    if not firsts:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.concatenate(firsts), np.concatenate(seconds)


def _limit(
    pairs: tuple[np.ndarray, np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Keep at most `MAX_PAIRS` pairs, drawn at random."""
    first, second = pairs
    if len(first) <= MAX_PAIRS:
        return first, second
    keep = np.sort(rng.choice(len(first), MAX_PAIRS, replace=False))
    return first[keep], second[keep]


def well_pairs(
    context: CorrectionContext, seed: int = 0
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the pairs of compound wells of each kind in `PAIR_KINDS`.

    Parameters
    ----------
    context : cytodxrx.correction.CorrectionContext
        The design of every well.
    seed : int, optional
        Seeds the draw when a kind has more than `MAX_PAIRS` pairs.

    Returns
    -------
    dict of str to tuple of numpy.ndarray
        For each kind, the indices of the first and second well of every pair,
        into the wells of ``context``.
    """
    rng = np.random.default_rng(seed)
    wells = np.where(context.is_compound)[0]
    compound = context.compound[wells]
    position = context.row[wells] * context.n_columns + context.column[wells]
    assert context.kind is not None
    kind = context.kind[wells]
    same_compound = _pairs_within(_group(compound, kind))
    same_position = _pairs_within(_group(position, kind))
    first, second = same_compound
    at_same_position = position[first] == position[second]
    other_first, other_second = same_position
    other_compound = compound[other_first] != compound[other_second]
    kinds = {
        PAIR_KINDS[0]: (first[~at_same_position], second[~at_same_position]),
        PAIR_KINDS[1]: (first[at_same_position], second[at_same_position]),
        PAIR_KINDS[2]: (other_first[other_compound], other_second[other_compound]),
    }
    return {
        name: tuple(wells[index] for index in _limit(pairs, rng))
        for name, pairs in kinds.items()
    }


def _group(*labels: np.ndarray) -> np.ndarray:
    """Return one integer per row, the same exactly for rows with the same labels."""
    frame = pd.DataFrame(
        {
            f"part_{i}": pd.Series(label, dtype=object).map(str)
            for i, label in enumerate(labels)
        }
    )
    return frame.groupby(list(frame), sort=False).ngroup().to_numpy()


def pair_similarity(
    values: np.ndarray,
    context: CorrectionContext,
    usable: np.ndarray,
    pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    spread: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return the correlation of every pair of wells of each kind.

    Features are centered within each plate first and then scaled by their
    within-plate standard deviation (using ``spread`` when given so before and
    after comparisons share identical feature weights).

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, in original units.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.
    usable : numpy.ndarray
        The features to use: finite in every well in use and not constant.
    pairs : dict
        The pairs of `well_pairs`.
    spread : numpy.ndarray, optional
        Per-feature scale to divide by after plate centering; by default
        computed from ``values``' within-plate standard deviation.

    Returns
    -------
    dict of str to numpy.ndarray
        The correlation of each pair, by kind.
    """
    in_use = context.role != "empty"
    work = values[:, usable]
    centered = center_within_groups(work[in_use], context.plate[in_use])
    if spread is None:
        spread = centered.std(axis=0)
        spread = np.where(spread > 0, spread, 1.0)
    standardized = np.zeros_like(work)
    standardized[in_use] = centered / spread
    rows = _unit_rows(standardized)
    chunk_size = 10_000
    correlations: dict[str, np.ndarray] = {}
    for name, (first, second) in pairs.items():
        result = np.empty(len(first), dtype=float)
        for start in range(0, len(first), chunk_size):
            stop = start + chunk_size
            result[start:stop] = np.einsum(
                "ij,ij->i", rows[first[start:stop]], rows[second[start:stop]]
            )
        correlations[name] = result
    return correlations


def replicate_check(
    before: np.ndarray,
    after: np.ndarray,
    context: CorrectionContext,
    usable: np.ndarray,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare how alike pairs of wells are before and after correcting.

    Parameters
    ----------
    before, after : numpy.ndarray
        Wells by features, in original units, before and after the corrections.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.
    usable : numpy.ndarray
        The features to use: finite in every well in use and not constant.
    seed : int, optional
        Seeds the draw when a kind has more than `MAX_PAIRS` pairs.

    Returns
    -------
    pandas.DataFrame
        One row per kind of pair: the number of pairs and the median
        correlation before and after; NaN where there are no pairs.
    """
    pairs = well_pairs(context, seed)
    in_use = context.role != "empty"
    before_centered = center_within_groups(
        before[in_use][:, usable], context.plate[in_use]
    )
    spread = before_centered.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    similarity = {
        "before": pair_similarity(before, context, usable, pairs, spread=spread),
        "after": pair_similarity(after, context, usable, pairs, spread=spread),
    }
    rows = []
    for name in PAIR_KINDS:
        count = len(pairs[name][0])
        rows.append(
            {
                "pairs": name,
                "count": count,
                **{
                    f"median {when}": float(np.median(values[name]))
                    if count
                    else np.nan
                    for when, values in similarity.items()
                },
            }
        )
    return pd.DataFrame(rows)
