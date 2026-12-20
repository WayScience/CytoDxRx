"""Tests that the calibration recovers the parameters of simulated screens."""

import dataclasses

import numpy as np
import pytest

from cytodxrx.calibration import (
    SimulationParameters,
    calibrate_to_screen,
    fit_profiles,
    participation_ratio,
)
from cytodxrx.plate import PlateFormat
from cytodxrx.simulation import PlantedArtifacts, simulate_experiment

# 384-well plates, four layouts of three replicate plates, 24 DMSO wells among
# the compounds of each layout
EXPERIMENT = simulate_experiment(
    PlateFormat(16, 24), n_layouts=4, plates_per_layout=3, interior_controls=24
)
TRUTH = SimulationParameters(
    n_features=20,
    active_fraction=0.3,
    effect_size=2.0,
    compound_noise=1.3,
    noise_growth=0.1,
    log_count_sd=0.3,
    plate_scale_sd=0.4,
    planted=PlantedArtifacts(
        control_column_offset=1.0, control_interior_offset=1.0, cell_count=0.5
    ),
)


def _fit(truth: SimulationParameters, seed: int) -> dict[str, float]:
    simulated = truth.simulate(EXPERIMENT, seed=seed)
    return fit_profiles(
        simulated.profiles, EXPERIMENT, simulated.features, "Metadata_Cell_Count"
    ).as_row()


def _mean_fit(truth: SimulationParameters, seeds: range) -> dict[str, float]:
    fits = [_fit(truth, seed) for seed in seeds]
    return {key: float(np.mean([fit[key] for fit in fits])) for key in fits[0]}


def test_the_parameters_of_a_simulated_screen_are_recovered() -> None:
    # Averaged over three screens: the effective number of features, the
    # compounds' effects and noise, the counts, the plate scales and the two
    # control offsets come back near what was drawn. (The interior offset is
    # one draw per screen and feature, so its size varies most.)
    fitted = _mean_fit(TRUTH, range(3))
    truth = TRUTH.as_row()
    assert fitted["n_features"] == pytest.approx(truth["n_features"], abs=2)
    assert fitted["active_fraction"] == pytest.approx(
        truth["active_fraction"], abs=0.06
    )
    assert fitted["log_count_sd"] == pytest.approx(truth["log_count_sd"], rel=0.1)
    # the effects within 15%: the median of the compounds above the null, with
    # the noise taken out, sits a little below the effect drawn, and the
    # compound noise, a median over all compounds, a little above
    for key in ("effect_size", "compound_noise"):
        assert fitted[key] == pytest.approx(truth[key], rel=0.15), key
    for key in ("plate_scale_sd", "control_column_offset", "cell_count"):
        assert fitted[key] == pytest.approx(truth[key], rel=0.25), key
    assert fitted["control_interior_offset"] == pytest.approx(1.0, rel=0.3)
    assert fitted["noise_growth"] == pytest.approx(truth["noise_growth"], abs=0.05)
    assert fitted["tilt"] == 0


def test_a_tilt_is_measured_and_not_counted_as_a_control_offset() -> None:
    # With only a tilt planted, its size comes back, and the column levels it
    # leaves in the control columns are not taken for control offsets.
    truth = dataclasses.replace(TRUTH, planted=PlantedArtifacts(tilt=0.7))
    fitted = _mean_fit(truth, range(3))
    assert fitted["tilt"] == pytest.approx(0.7, rel=0.2)
    assert fitted["control_column_offset"] < 0.4
    assert fitted["control_interior_offset"] < 0.4


def test_the_participation_ratio_counts_independent_features() -> None:
    rng = np.random.default_rng(0)
    independent = rng.normal(size=(5000, 10))
    assert participation_ratio(independent) == pytest.approx(10, rel=0.02)
    shared = rng.normal(size=(5000, 1)) + 0.01 * independent
    assert participation_ratio(shared) == pytest.approx(1, rel=0.02)


def test_the_calibration_corrects_what_the_fit_misses() -> None:
    # With weak effects, many active compounds stay below the null, so the fit
    # counts too few; corrected by simulation, the share comes back nearer.
    truth = dataclasses.replace(TRUTH, active_fraction=0.4, effect_size=1.0)
    simulated = truth.simulate(EXPERIMENT, seed=0)
    args = (simulated.profiles, EXPERIMENT, simulated.features, "Metadata_Cell_Count")
    fitted = fit_profiles(*args)
    calibrated = calibrate_to_screen(*args)
    assert abs(calibrated.active_fraction - 0.4) < abs(fitted.active_fraction - 0.4)
