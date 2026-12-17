"""Tests of the benchmark and the baseline performance it expects of CytoDxRx.

The baseline floors are minimums a person set for what CytoDxRx must keep doing,
below what the full sweep shows (docs/benchmark.md); a change that drops below one
needs a reason. The full sweep runs with ``-m benchmark`` and
``CYTODXRX_BENCHMARK=1``.
"""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cytodxrx.benchmark import (
    HIT_MODELS,
    BenchmarkSetting,
    area_under_curve,
    b_score,
    control_robust_z,
    run_setting,
    run_sweep,
    score_method,
    summarize,
)
from cytodxrx.correction import build_correction_context
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.simulation import PlantedArtifacts, simulate_experiment

STATIC = Path(__file__).parents[1] / "docs" / "_static"

EXPERIMENT = simulate_experiment(interior_controls=8)
SHARED = HIT_MODELS["shared direction"]
FOUND = [f"found_{name}" for name in CORRECTION_ORDER]


def _context(values: np.ndarray):
    """A context for the simulated design, with made-up values."""
    design = EXPERIMENT.design
    wells = design[design["Metadata_Role"] != "empty"]
    profiles = wells[["Metadata_Plate", "Metadata_Well"]].reset_index(drop=True)
    for k in range(values.shape[1]):
        profiles[f"f{k}"] = values[:, k]
    features = [f"f{k}" for k in range(values.shape[1])]
    return build_correction_context(profiles, EXPERIMENT, features)


N_WELLS = int((EXPERIMENT.design["Metadata_Role"] != "empty").sum())


def test_robust_z_puts_each_plate_s_controls_at_median_0_and_mad_1() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(10, 3, size=(N_WELLS, 2))
    context = _context(values)
    scaled = control_robust_z(values, context)
    for plate in set(context.plate):
        controls = scaled[(context.plate == plate) & context.is_control]
        np.testing.assert_allclose(np.median(controls, axis=0), 0, atol=1e-12)
        mad = np.median(np.abs(controls - np.median(controls, axis=0)), axis=0)
        np.testing.assert_allclose(1.4826 * mad, 1, rtol=1e-6)


def test_the_b_score_removes_a_row_plus_column_pattern() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(N_WELLS, 1))
    context = _context(noise)
    pattern = (
        3 * rng.normal(size=8)[context.row]
        + 3 * rng.normal(size=12)[context.column - 1]
    )
    # median polish also removes the noise's own row and column medians, so the
    # scores with the pattern are compared with the scores of the noise alone
    with_pattern = b_score(noise + pattern[:, None], context)
    assert np.corrcoef(with_pattern[:, 0], b_score(noise, context)[:, 0])[0, 1] > 0.95


@pytest.mark.parametrize(
    ("scores", "positive", "expected"),
    [
        ([1, 2, 3, 4], [False, False, True, True], 1.0),
        ([4, 3, 2, 1], [False, False, True, True], 0.0),
        # pairs (positive, negative): (2, 1) wins, (2, 3) loses, (4, 1) and (4, 3)
        # win: 3 of 4
        ([1, 2, 3, 4], [False, True, False, True], 0.75),
        ([1, 1], [False, True], 0.5),
    ],
)
def test_auc(scores: list[float], positive: list[bool], expected: float) -> None:
    assert area_under_curve(np.array(scores), np.array(positive)) == expected


@pytest.mark.parametrize(("left_share", "expected"), [(0.0, 0.0), (1.0, 1.0)])
def test_artifact_left_is_the_share_of_the_planted_variance(
    left_share: float, expected: float
) -> None:
    rng = np.random.default_rng(0)
    clean = rng.normal(size=(N_WELLS, 3))
    context = _context(clean)
    artifact = rng.normal(size=(N_WELLS, 3))
    effect = np.zeros_like(clean)
    scores = score_method(
        clean + left_share * artifact, clean, artifact, effect, context
    )
    assert scores["artifact_left"] == pytest.approx(expected)


def test_the_figure_and_tables_on_the_page_come_from_one_sweep() -> None:
    # docs/make_benchmark.py stamps every output with its sweep's identifier
    scores = pd.read_csv(STATIC / "benchmark.csv")["sweep"].unique()
    table = pd.read_csv(STATIC / "benchmark_table.csv")["sweep"].unique()
    figure = Image.open(STATIC / "benchmark.png").info["Description"]
    assert len(scores) == 1
    assert list(table) == list(scores)
    assert figure == f"sweep {scores[0]}"


def test_one_active_compound_gives_a_correlation() -> None:
    # One active compound with 30 different feature effects is 30 values to
    # correlate, enough for a correlation; it is not undefined for lack of a
    # second compound.
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(N_WELLS, 30))
    context = _context(noise)
    effect = np.zeros_like(noise)
    active = context.compound == context.compound[context.is_compound][0]
    effect[active] = rng.normal(size=30)
    scores = score_method(noise + effect, noise, np.zeros_like(noise), effect, context)
    assert np.isfinite(scores["correlation"])


def _mean_scores(setting: BenchmarkSetting, seeds: range) -> pd.DataFrame:
    tables = [run_setting(replace(setting, seed=seed)) for seed in seeds]
    return pd.concat(tables).groupby("method").mean(numeric_only=True)


# Baseline expectations, at the high hit rate (50%, hits sharing a direction)
# where Mpindi et al. (2015) found plate-median normalizations to fail.
HIGH_HIT_RATE = BenchmarkSetting(0.5, effect_size=SHARED[0], effect_mean=SHARED[1])


def test_with_nothing_planted_nothing_is_corrected_at_a_high_hit_rate() -> None:
    scores = _mean_scores(HIGH_HIT_RATE, range(3))
    assert (scores[FOUND] == 0).all(axis=None)
    assert scores.loc["cytodxrx", "auc"] == scores.loc["no_correction", "auc"]


@pytest.mark.parametrize(
    ("planted", "method", "max_artifact_left", "min_auc"),
    [
        # a tilt as large as the well noise: most of it is removed and hits are
        # ranked nearly as well as without it
        (PlantedArtifacts(tilt=1.0), "cytodxrx", 0.35, 0.95),
        # the cell count adjusted by each well's own count
        (PlantedArtifacts(cell_count=1.0), "cytodxrx_observed_count", 0.9, 0.95),
        # all four together
        (
            PlantedArtifacts(
                tilt=0.5,
                control_column_offset=1.0,
                control_interior_offset=1.0,
                cell_count=0.5,
            ),
            "cytodxrx",
            0.8,
            0.95,
        ),
    ],
    ids=["tilt", "cell_count", "all"],
)
def test_baseline_at_a_high_hit_rate(
    planted: PlantedArtifacts, method: str, max_artifact_left: float, min_auc: float
) -> None:
    scores = _mean_scores(replace(HIGH_HIT_RATE, planted=planted), range(2))
    assert scores.loc[method, "artifact_left"] < max_artifact_left
    assert scores.loc[method, "auc"] > min_auc
    assert scores.loc[method, "auc"] > scores.loc["no_correction", "auc"]


def test_the_b_score_loses_hits_at_a_high_hit_rate() -> None:
    # the reference result of Mpindi et al.: when half the compounds are hits
    # that share a direction, median polish takes them for row and column effects
    scores = _mean_scores(HIGH_HIT_RATE, range(2))
    assert scores.loc["b_score", "auc"] < 0.9
    assert scores.loc["cytodxrx", "auc"] > 0.95


@pytest.mark.benchmark
@pytest.mark.skipif(
    not os.environ.get("CYTODXRX_BENCHMARK"), reason="set CYTODXRX_BENCHMARK=1"
)
def test_false_corrections_stay_near_the_significance_level() -> None:
    # 2 hit models x 5 hit rates x 10 seeds = 100 screens without artifacts and 4
    # tests each; at a level of 0.01 about 4 false findings are expected, and more
    # than 10 happen with a probability below 0.003
    results = run_sweep(artifact_settings={"none": PlantedArtifacts()})
    false_findings = int(
        results.loc[results["method"] == "cytodxrx", FOUND].sum().sum()
    )
    assert false_findings <= 10
    assert len(summarize(results)) == 2 * 5 * 4
