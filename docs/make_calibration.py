"""Fit the simulator to real screens, and check the fit on held-out plates.

Each screen's plates are split in two halves with whole replicate sets. The
simulator is calibrated on the first half (`calibrate_to_screen`); its
parameters then simulate the second half's design three times. Each half and
each simulation is fitted the same way (`fit_simulation_parameters`): when the
simulator reproduces the screen, the fits of the simulations match the fit of
the real second half.

The screens are read as the large-data tests read them; see
``tests/large_data.py`` for the environment variables. Run:

    CYTODXRX_LARGE_DATA=1 CYTODXRX_CARDIAC_DIR=... CYTODXRX_PCCMA_DIR=... \\
        uv run python docs/make_calibration.py

It writes ``docs/_static/calibration.csv`` (every fit) and
``docs/_static/calibration_parameters.csv`` (the calibrated parameters).
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from large_data import (
    SCREEN_WELL_MEDIANS,
    cardiac_screen_experiment,
    cpjump1_a549_experiment,
    pccma_screen,
)

from cytodxrx.atomic_files import write_atomically
from cytodxrx.calibration import calibrate_to_screen, fit_profiles
from cytodxrx.design import PLATE
from cytodxrx.experiment import Experiment
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import experiment_from_file
from cytodxrx.plate_layout import find_plate_layouts
from cytodxrx.profiles_io import read_profiles

COUNT = "Metadata_Cell_Count"
OUTPUT = Path(__file__).parent / "_static" / "calibration.csv"
PARAMETERS = OUTPUT.with_name("calibration_parameters.csv")
PARAMETER_NAMES = {
    "n_features": "features",
    "active_fraction": "active share",
    "effect_size": "effect size",
    "compound_noise": "compound noise",
    "noise_growth": "noise growth",
    "log_count_sd": "log count SD",
    "plate_scale_sd": "plate scale SD",
    "control_column_offset": "control column",
    "control_interior_offset": "control interior",
    "cell_count": "cell count",
}
N_SIMULATIONS = 3


def _from_file(path: Path) -> tuple[pd.DataFrame, Experiment, list[str], str | None]:
    """Read a screen written as an experiment file."""
    experiment_file = read_experiment_file(path)
    experiment = experiment_from_file(experiment_file)
    profiles = read_profiles(experiment_file.profiles)
    count = experiment_file.cell_count_column
    features = [f for f in experiment.check_profiles(profiles) if f != count]
    return profiles, experiment, features, count


def _screens(folder: Path) -> dict:
    """Read every screen whose data is here."""
    screens = {}
    for name in ("cardiac", "cpjump1"):
        (folder / name).mkdir()
    if SCREEN_WELL_MEDIANS.exists():
        screens["cardiac screen"] = _from_file(
            cardiac_screen_experiment(folder / "cardiac")
        )
    screens["CPJUMP1 A549"] = _from_file(cpjump1_a549_experiment(folder / "cpjump1"))
    for name in ("CHP-134", "SK-N-AS"):
        data = pccma_screen(name)
        if data is not None:
            wells, experiment, features = data
            screens[f"pccma {name}"] = (wells, experiment, features, COUNT)
    return screens


def _halves(experiment: Experiment) -> tuple[set, set]:
    """Split the plates in two, each half with whole replicate sets.

    With several plate layouts, alternate layouts go to each half, so each half
    keeps every replicate of its compounds; with one layout, alternate plates.
    """
    layouts = find_plate_layouts(experiment.design)
    numbers = sorted(set(layouts["Metadata_Plate_Layout"]))
    if len(numbers) > 1:
        first_layouts = set(numbers[::2])
        in_first = layouts["Metadata_Plate_Layout"].isin(first_layouts)
        return set(layouts.loc[in_first, PLATE]), set(layouts.loc[~in_first, PLATE])
    plates = sorted(layouts[PLATE])
    return set(plates[::2]), set(plates[1::2])


def _subset(
    profiles: pd.DataFrame, experiment: Experiment, plates: set
) -> tuple[pd.DataFrame, Experiment]:
    design = experiment.design[experiment.design[PLATE].isin(plates)]
    rows = profiles["Metadata_Plate"].isin(plates)
    return profiles[rows].reset_index(drop=True), Experiment(
        experiment.plate_format, design.reset_index(drop=True)
    )


def main() -> None:
    """Fit every screen and write the table."""
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for name, (profiles, experiment, features, count) in _screens(
            Path(folder)
        ).items():
            first, second = _halves(experiment)
            if not second:
                print(f"{name}: one plate per layout, not split")
                continue
            first_part = _subset(profiles, experiment, first)
            second_part = _subset(profiles, experiment, second)
            for half, part in (
                ("first half", first_part),
                ("second half", second_part),
            ):
                row = fit_profiles(*part, features, count).as_row()
                rows.append({"screen": name, "fit": f"{half}, fitted", **row})
            calibrated = calibrate_to_screen(*first_part, features, count)
            rows.append(
                {"screen": name, "fit": "first half, calibrated", **calibrated.as_row()}
            )
            print(name, calibrated.as_row(), flush=True)
            design = second_part[1]
            for seed in range(N_SIMULATIONS):
                simulated = calibrated.simulate(design, seed=100 + seed)
                row = fit_profiles(
                    simulated.profiles, design, simulated.features, COUNT
                ).as_row()
                rows.append(
                    {
                        "screen": name,
                        "fit": f"simulated second half {seed}, fitted",
                        **row,
                    }
                )
    table = pd.DataFrame(rows).round(3)
    write_atomically(OUTPUT, table.to_csv(index=False))
    calibrated = table[table["fit"] == "first half, calibrated"].drop(columns="fit")
    write_atomically(
        PARAMETERS,
        calibrated.round(2).rename(columns=PARAMETER_NAMES).to_csv(index=False),
    )
    print(table.to_string())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
