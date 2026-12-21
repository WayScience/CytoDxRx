"""Tests of the design study on a few simulated screens."""

from cytodxrx.calibration import SimulationParameters
from cytodxrx.design_study import StudyDesign, run_cell
from cytodxrx.simulation import PlantedArtifacts

SCREEN = SimulationParameters(
    n_features=6,
    active_fraction=0.5,
    effect_size=1.0,
    compound_noise=1.0,
    noise_growth=0.0,
    log_count_sd=0.25,
    plate_scale_sd=0.4,
    planted=PlantedArtifacts(tilt=5.0),
)


def test_parameters_survive_a_round_trip_through_a_row() -> None:
    assert SimulationParameters.from_row(SCREEN.as_row()) == SCREEN


def test_a_cell_records_every_test_of_every_screen() -> None:
    # A large planted tilt is found in each of two screens; the screen's own
    # tilt of 5 is replaced by what is planted.
    cell = run_cell(SCREEN, StudyDesign("base"), PlantedArtifacts(tilt=2.0), range(2))
    assert len(cell) == 8
    assert set(cell.columns) == {
        "seed",
        "technical_artifact",
        "tested",
        "p_value",
        "found",
    }
    tilt = cell[cell["technical_artifact"] == "tilt"]
    assert tilt["found"].all()


def test_without_interior_controls_the_interior_offset_is_untested() -> None:
    cell = run_cell(
        SCREEN, StudyDesign("none", interior_controls=0), PlantedArtifacts(), range(1)
    )
    interior = cell.set_index("technical_artifact").loc["control_interior_offset"]
    assert not interior["tested"]
