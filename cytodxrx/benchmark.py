"""A benchmark of the corrections on simulated screens with known truth.

It follows Mpindi et al. (2015), who simulated plates with known hits at hit rates
from 5% to 42% and asked how normalizations keep hits apart from inactive wells.
Here each simulated experiment (`cytodxrx.simulation`) is drawn twice with the same
seed: once with planted artifacts and once without, so the noise and the compound
effects are the same and the difference is the artifact alone.

Each method turns the profiles into robust z-scores per plate:

- ``no_correction``: centered on the median of each plate's control wells and
  divided by 1.4826 times their median absolute deviation (MAD).
- ``cytodxrx``: the corrections found by `run_corrections` with its defaults
  (the cell count is tested but not adjusted), then as ``no_correction``.
- ``cytodxrx_observed_count``: as ``cytodxrx``, with the cell count adjusted by
  each well's own count (``mode="observed"``).
- ``b_score``: Tukey's median polish of each plate's rows and columns, with the
  residuals divided by 1.4826 times their MAD (Brideau et al., 2003).

And is scored against the truth:

- ``artifact_left``: the variance of (output with the artifact minus output
  without it), over the variance of the planted artifact; both centered within
  plate and feature, over the wells in use. 0 removes it all, 1 leaves it.
- ``correlation``: of each active compound's mean profile over its replicate
  wells with its true effect, over active compounds and features.
- ``sensitivity`` and ``specificity``: a compound is called a hit when the root
  mean square of its mean profile is above `HIT_THRESHOLD`.
- ``auc``: how well that score ranks active compounds above inactive ones.
- ``found_<artifact>``: whether CytoDxRx found each artifact; when it was not
  planted, a false correction.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from cytodxrx.correction import CorrectionContext, build_correction_context
from cytodxrx.correction_pipeline import found, run_corrections
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.decision_rules import MAD_TO_STANDARD_DEVIATION, SCALE_EPSILON
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_experiment,
    simulate_profiles,
)

HIT_THRESHOLD = 1.0
"""A compound is a hit when the root mean square of its mean robust z-scores is
above this. Without an effect or artifact, the mean of two replicates has a
standard deviation of 0.71 per feature, so with 30 features a null compound's
score is about 0.71 and rarely above 1."""

MEDIAN_POLISH_ITERATIONS = 10
"""The sweeps of Tukey's median polish in `b_score`."""

METHODS: tuple[str, ...] = (
    "no_correction",
    "cytodxrx",
    "cytodxrx_observed_count",
    "b_score",
)

HIT_RATES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.35, 0.5)
"""The hit rates of the sweep: Mpindi et al. found B-scores reliable only below 20%."""

ARTIFACT_SETTINGS: dict[str, PlantedArtifacts] = {
    "none": PlantedArtifacts(),
    "tilt 0.5": PlantedArtifacts(tilt=0.5),
    "tilt 1": PlantedArtifacts(tilt=1.0),
    "control column 1": PlantedArtifacts(control_column_offset=1.0),
    "control column 2": PlantedArtifacts(control_column_offset=2.0),
    "control interior 1": PlantedArtifacts(control_interior_offset=1.0),
    "control interior 2": PlantedArtifacts(control_interior_offset=2.0),
    "cell count 0.5": PlantedArtifacts(cell_count=0.5),
    "cell count 1": PlantedArtifacts(cell_count=1.0),
    "all": PlantedArtifacts(
        tilt=0.5, control_column_offset=1.0, control_interior_offset=1.0, cell_count=0.5
    ),
}
"""The planted artifacts of the sweep, one at a time and all together; sizes are
standard deviations in units of the well noise (see `PlantedArtifacts`)."""

HIT_MODELS: dict[str, tuple[float, float]] = {
    "random direction": (1.0, 0.0),
    "shared direction": (0.5, 1.0),
}
"""The effects of active compounds: (standard deviation, mean) per feature. With
a shared direction, as with the inhibitors of Mpindi et al., hits move the median
of a row or column, which median polish then takes for a position effect."""


@dataclass(frozen=True)
class BenchmarkSetting:
    """One simulated screen of the benchmark.

    Attributes
    ----------
    hit_rate : float
        The chance that a compound is active.
    planted : cytodxrx.simulation.PlantedArtifacts
        The planted artifacts.
    seed : int
        The seed of the profiles.
    effect_size : float
        The standard deviation of an active compound's effect on each feature.
    effect_mean : float
        The mean of an active compound's effect on each feature.
    interior_controls : int
        DMSO wells among the compounds of each layout, so that the control-to-
        interior offset can be separated from biology.
    n_features : int
        The number of features.
    """

    hit_rate: float
    planted: PlantedArtifacts = field(default_factory=PlantedArtifacts)
    seed: int = 0
    effect_size: float = 1.0
    effect_mean: float = 0.0
    interior_controls: int = 8
    n_features: int = 30


def _plate_groups(plates: np.ndarray) -> list[np.ndarray]:
    """Return the indexes of the wells of each plate."""
    return [np.where(plates == plate)[0] for plate in pd.unique(plates)]


def control_robust_z(values: np.ndarray, context: CorrectionContext) -> np.ndarray:
    """Scale each plate on its control wells, as pycytominer's ``mad_robustize``.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, in original units.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.

    Returns
    -------
    numpy.ndarray
        ``(values - median) / (1.4826 * MAD + 1e-18)``, with the median and MAD of
        the plate's control wells; empty wells are NaN.
    """
    scaled = np.full(values.shape, np.nan)
    for index in _plate_groups(context.plate):
        in_use = index[context.role[index] != "empty"]
        controls = index[context.is_control[index]]
        center = np.median(values[controls], axis=0)
        mad = np.median(np.abs(values[controls] - center), axis=0)
        scaled[in_use] = (values[in_use] - center) / (
            MAD_TO_STANDARD_DEVIATION * mad + SCALE_EPSILON
        )
    return scaled


def b_score(values: np.ndarray, context: CorrectionContext) -> np.ndarray:
    """Compute B-scores: median polish residuals over their MAD, per plate.

    Tukey's median polish removes a row and a column level from each plate and
    feature by alternately subtracting row and column medians; the residuals are
    divided by 1.4826 times their median absolute deviation (Brideau et al.,
    2003). Every well in use (compounds and controls) takes part.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, in original units.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.

    Returns
    -------
    numpy.ndarray
        Wells by features; empty wells are NaN.
    """
    scores = np.full(values.shape, np.nan)
    for index in _plate_groups(context.plate):
        in_use = index[context.role[index] != "empty"]
        rows = context.row[in_use]
        _, columns = np.unique(context.column[in_use], return_inverse=True)
        _, rows = np.unique(rows, return_inverse=True)
        grid = np.full(
            (int(np.max(rows)) + 1, int(np.max(columns)) + 1, values.shape[1]), np.nan
        )
        grid[rows, columns] = values[in_use]
        for _ in range(MEDIAN_POLISH_ITERATIONS):
            grid -= np.nanmedian(grid, axis=1, keepdims=True)
            grid -= np.nanmedian(grid, axis=0, keepdims=True)
        residuals = grid[rows, columns]
        center = np.median(residuals, axis=0)
        mad = np.median(np.abs(residuals - center), axis=0)
        scores[in_use] = (residuals - center) / (
            MAD_TO_STANDARD_DEVIATION * mad + SCALE_EPSILON
        )
    return scores


def _plate_centered(values: np.ndarray, plates: np.ndarray) -> np.ndarray:
    """Subtract the mean of each plate and feature."""
    centered = values.copy()
    for index in _plate_groups(plates):
        centered[index] -= centered[index].mean(axis=0)
    return centered


def area_under_curve(scores: np.ndarray, positive: np.ndarray) -> float:
    """Return the area under the ROC curve of a score.

    Parameters
    ----------
    scores : numpy.ndarray
        One score per item; higher means more likely positive.
    positive : numpy.ndarray
        Whether each item is positive.

    Returns
    -------
    float
        The chance that a positive scores above a negative, with ties counting
        half; NaN without positives or negatives.
    """
    n_positive = int(positive.sum())
    n_negative = len(positive) - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Return Pearson's correlation; NaN for fewer than two values or no spread."""
    if len(first) < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:  # noqa: PLR2004
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def compound_profiles(
    values: np.ndarray, context: CorrectionContext
) -> tuple[np.ndarray, np.ndarray]:
    """Average each compound's replicate wells.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.

    Returns
    -------
    tuple of numpy.ndarray
        The compounds, sorted, and their mean profiles (compounds by features).
    """
    is_compound = context.is_compound
    frame = pd.DataFrame(values[is_compound])
    means = frame.groupby(context.compound[is_compound]).mean()
    return means.index.to_numpy(), means.to_numpy()


def score_method(
    output: np.ndarray,
    clean_output: np.ndarray,
    artifact: np.ndarray,
    compound_effect: np.ndarray,
    context: CorrectionContext,
) -> dict[str, float]:
    """Score one method's output against the truth.

    Parameters
    ----------
    output : numpy.ndarray
        Wells by features: the method's robust z-scores of the profiles with the
        artifacts.
    clean_output : numpy.ndarray
        The same for the same profiles without the artifacts.
    artifact : numpy.ndarray
        Wells by features: the planted artifacts, in units of the well noise.
    compound_effect : numpy.ndarray
        Wells by features: the true effect of each well's compound.
    context : cytodxrx.correction.CorrectionContext
        The design of every well.

    Returns
    -------
    dict of str to float
        ``artifact_left`` (NaN when nothing is planted), ``correlation``,
        ``sensitivity``, ``specificity`` and ``auc``; see the module docstring.
    """
    in_use = context.role != "empty"
    plates = context.plate[in_use]
    planted = _plate_centered(artifact[in_use], plates)
    left = _plate_centered((output - clean_output)[in_use], plates)
    planted_variance = float(np.mean(planted**2))
    artifact_left = (
        float(np.mean(left**2)) / planted_variance
        if planted_variance > 0
        else float("nan")
    )

    _, profiles = compound_profiles(output, context)
    _, effects = compound_profiles(compound_effect, context)
    active = np.any(effects != 0, axis=1)
    score = np.sqrt(np.mean(profiles**2, axis=1))
    called = score > HIT_THRESHOLD
    return {
        "artifact_left": artifact_left,
        "correlation": _correlation(profiles[active].ravel(), effects[active].ravel()),
        "sensitivity": float(called[active].mean()) if active.any() else np.nan,
        "specificity": float((~called[~active]).mean()) if (~active).any() else np.nan,
        "auc": area_under_curve(score, active),
    }


def _method_outputs(
    profiles: pd.DataFrame, setting: BenchmarkSetting, features: list[str]
) -> tuple[dict[str, np.ndarray], dict[str, bool], CorrectionContext]:
    """Run every method on one set of profiles; also say what CytoDxRx found."""
    experiment = simulate_experiment(interior_controls=setting.interior_controls)
    context = build_correction_context(
        profiles, experiment, features, "Metadata_Cell_Count"
    )
    values = profiles[features].to_numpy(dtype=float)
    outputs = {
        "no_correction": control_robust_z(values, context),
        "b_score": b_score(values, context),
    }
    findings: dict[str, bool] = {}
    for method, options in (
        ("cytodxrx", {}),
        ("cytodxrx_observed_count", {"cell_count": {"mode": "observed"}}),
    ):
        run = run_corrections(
            profiles,
            experiment,
            features,
            list(CORRECTION_ORDER),
            cell_count_column="Metadata_Cell_Count",
            correction_options=options,
        )
        outputs[method] = control_robust_z(run.corrected_values, context)
        if method == "cytodxrx":
            findings = {
                f"found_{result.technical_artifact}": found(result.evidence)
                for result in run.results
            }
    return outputs, findings, context


def run_setting(setting: BenchmarkSetting) -> pd.DataFrame:
    """Simulate one screen with and without its artifacts, and score every method.

    Parameters
    ----------
    setting : BenchmarkSetting
        The hit rate, the planted artifacts and the seed.

    Returns
    -------
    pandas.DataFrame
        One row per method in `METHODS`, with ``hit_rate``, ``effect_size``,
        ``effect_mean``, ``seed``, the planted
        sizes, the scores of `score_method` and, on every row, what CytoDxRx found
        (``found_<artifact>``).
    """
    experiment = simulate_experiment(interior_controls=setting.interior_controls)

    def simulate(planted: PlantedArtifacts):  # noqa: ANN202
        return simulate_profiles(
            experiment,
            planted,
            n_features=setting.n_features,
            seed=setting.seed,
            active_fraction=setting.hit_rate,
            effect_size=setting.effect_size,
            effect_mean=setting.effect_mean,
        )

    simulated = simulate(setting.planted)
    clean = simulate(PlantedArtifacts())
    outputs, findings, context = _method_outputs(
        simulated.profiles, setting, simulated.features
    )
    clean_outputs, _, _ = _method_outputs(clean.profiles, setting, clean.features)
    planted = {
        f"planted_{name}": getattr(setting.planted, name) for name in CORRECTION_ORDER
    }
    rows = []
    for method in METHODS:
        scores = score_method(
            outputs[method],
            clean_outputs[method],
            simulated.truth["artifact"],
            simulated.truth["compound_effect"],
            context,
        )
        rows.append(
            {
                "method": method,
                "hit_rate": setting.hit_rate,
                "effect_size": setting.effect_size,
                "effect_mean": setting.effect_mean,
                "seed": setting.seed,
                **planted,
                **scores,
                **findings,
            }
        )
    return pd.DataFrame(rows)


def run_sweep(
    hit_rates: tuple[float, ...] = HIT_RATES,
    artifact_settings: dict[str, PlantedArtifacts] | None = None,
    seeds: range | list[int] = range(10),
    hit_models: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Run the benchmark over hit models, hit rates, planted artifacts and seeds.

    Parameters
    ----------
    hit_rates : tuple of float, optional
        The hit rates; by default `HIT_RATES`.
    artifact_settings : dict of str to PlantedArtifacts, optional
        Named artifacts to plant; by default `ARTIFACT_SETTINGS`.
    seeds : range or list of int, optional
        The seeds; each gives one simulated screen per setting.
    hit_models : dict of str to tuple of float, optional
        Named (standard deviation, mean) of the effects of active compounds; by
        default `HIT_MODELS`.

    Returns
    -------
    pandas.DataFrame
        The rows of `run_setting`, with the names of the hit model in ``hits``
        and of the artifact setting in ``artifacts``.
    """
    artifact_settings = artifact_settings or ARTIFACT_SETTINGS
    hit_models = hit_models or HIT_MODELS
    tables = []
    for hits, (effect_size, effect_mean) in hit_models.items():
        base = BenchmarkSetting(0.0, effect_size=effect_size, effect_mean=effect_mean)
        for name, planted in artifact_settings.items():
            for hit_rate in hit_rates:
                for seed in seeds:
                    table = run_setting(
                        replace(base, hit_rate=hit_rate, planted=planted, seed=seed)
                    )
                    table.insert(0, "artifacts", name)
                    table.insert(0, "hits", hits)
                    tables.append(table)
    return pd.concat(tables, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average the scores of a sweep over seeds.

    Parameters
    ----------
    results : pandas.DataFrame
        The output of `run_sweep`.

    Returns
    -------
    pandas.DataFrame
        One row per hit model, artifact setting, hit rate and method, with the
        mean of each
        score and of each ``found_<artifact>`` (the share of screens in which
        CytoDxRx found it).
    """
    scores = [
        "artifact_left",
        "correlation",
        "sensitivity",
        "specificity",
        "auc",
        *(f"found_{name}" for name in CORRECTION_ORDER),
    ]
    return (
        results.groupby(["hits", "artifacts", "hit_rate", "method"], sort=False)[scores]
        .mean()
        .reset_index()
    )
