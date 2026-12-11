"""Validation on simulated experiments with planted artifacts.

Each detector must find its artifact when it is planted and stay quiet when nothing
is planted, at about the rate the significance level promises, and each fit must
recover what was planted.
"""

import numpy as np
import pytest

from cytodxrx.correction_pipeline import found, run_corrections
from cytodxrx.decision_rules import SIGNIFICANCE_LEVEL
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_experiment,
    simulate_profiles,
)

ALL = ["control_column_offset", "control_interior_offset", "cell_count", "tilt"]
EXPERIMENT = simulate_experiment()


def _run(planted: PlantedArtifacts, seed: int = 1, **options: object):
    simulated = simulate_profiles(EXPERIMENT, planted, seed=seed)
    run = run_corrections(
        simulated.profiles,
        EXPERIMENT,
        simulated.features,
        ALL,
        cell_count_column="Metadata_Cell_Count",
        **options,
    )
    return simulated, run


def test_nothing_is_found_when_nothing_is_planted() -> None:
    _, run = _run(PlantedArtifacts())
    assert [found(r.evidence) for r in run.results] == [False] * 4


@pytest.mark.parametrize(
    ("artifact", "planted"),
    [
        ("control_column_offset", PlantedArtifacts(control_column_offset=1.0)),
        ("control_interior_offset", PlantedArtifacts(control_interior_offset=2.0)),
        ("cell_count", PlantedArtifacts(cell_count=1.0)),
        ("tilt", PlantedArtifacts(tilt=0.5)),
    ],
)
def test_a_planted_artifact_is_found(artifact: str, planted: PlantedArtifacts) -> None:
    _, run = _run(planted)
    assert found(run.result(artifact).evidence)


def test_false_findings_stay_near_the_significance_level() -> None:
    # 15 experiments without artifacts and 4 detectors are 60 tests; at a level of
    # 0.01 about 0.6 false findings are expected, and 3 or more happen with a
    # probability below 0.03.
    false_findings = 0
    for seed in range(15):
        _, run = _run(PlantedArtifacts(), seed=seed)
        false_findings += sum(found(r.evidence) for r in run.results)
    assert false_findings <= 2
    assert SIGNIFICANCE_LEVEL == 0.01


def test_the_tilt_fit_recovers_the_planted_tilt() -> None:
    # A tilt as large as the well noise; each position is seen once per layout
    # (four layouts), so the recovery is limited by noise and compound effects.
    simulated, run = _run(PlantedArtifacts(tilt=1.0))
    context = run.context
    compound = context.is_compound
    truth = simulated.truth
    layouts = list(dict.fromkeys(context.plate_layout))
    plates = list(dict.fromkeys(context.plate))
    amplitude = truth["amplitude"][[layouts.index(x) for x in context.plate_layout]]
    scale = truth["plate_scale"][[plates.index(p) for p in context.plate]]
    planted = (
        amplitude[:, None]
        * (truth["row_level"][context.row] + truth["column_level"][context.column - 1])
        * scale
    )
    fitted = -run.result("tilt").shift
    # compare within each plate, where a constant offset is not a tilt
    planted_centered = planted - _plate_means(planted, context.plate)
    fitted_centered = fitted - _plate_means(fitted, context.plate)
    correlation = np.corrcoef(
        planted_centered[compound].ravel(), fitted_centered[compound].ravel()
    )[0, 1]
    assert correlation > 0.9


def _plate_means(values: np.ndarray, plates: np.ndarray) -> np.ndarray:
    means = np.zeros_like(values)
    for plate in set(plates):
        means[plates == plate] = values[plates == plate].mean(axis=0)
    return means


def test_after_the_corrections_the_tilt_is_no_longer_found() -> None:
    simulated, run = _run(PlantedArtifacts(tilt=0.5))
    corrected = simulated.profiles.copy()
    corrected[simulated.features] = run.corrected_values
    rerun = run_corrections(
        corrected,
        EXPERIMENT,
        simulated.features,
        ["tilt"],
        cell_count_column="Metadata_Cell_Count",
    )
    assert not found(rerun.result("tilt").evidence)


def test_the_cell_count_slopes_are_recovered() -> None:
    simulated, run = _run(PlantedArtifacts(cell_count=1.0))
    slopes = run.result("cell_count").parameters["slopes"]["slope"].to_numpy()
    assert np.corrcoef(slopes, simulated.truth["slope"])[0, 1] > 0.9


def test_after_alignment_the_control_columns_agree() -> None:
    simulated, run = _run(PlantedArtifacts(control_column_offset=1.0))
    corrected = simulated.profiles.copy()
    corrected[simulated.features] = run.corrected_values
    rerun = run_corrections(
        corrected, EXPERIMENT, simulated.features, ["control_column_offset"]
    )
    assert not found(rerun.result("control_column_offset").evidence)
