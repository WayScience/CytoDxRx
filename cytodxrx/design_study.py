"""How often CytoDxRx's tests fire, with and without artifacts, by plate design.

A study cell is a calibrated screen (`cytodxrx.calibration.SimulationParameters`),
a plate design (`StudyDesign`) and one planted artifact of one size, or none.
`run_cell` simulates the cell's screens, one per seed, runs every test, and
records what each found:

- with nothing planted, the share of screens in which a test finds its artifact
  is its false-positive rate, which the significance level bounds;
- with an artifact planted, the share in which its own test finds it is the
  test's power, which grows with the size and with the controls the design
  gives it.

``docs/make_design_study.py`` runs the study and ``docs/design.md`` draws the
design minimums from it.
"""

import dataclasses
from dataclasses import dataclass

import pandas as pd

from cytodxrx.calibration import SimulationParameters
from cytodxrx.correction_pipeline import found, run_corrections
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat
from cytodxrx.simulation import PlantedArtifacts, simulate_experiment

PLATE_FORMAT = PlateFormat(16, 24)
"""The study's plates: 384 wells."""


@dataclass(frozen=True)
class StudyDesign:
    """A plate design of the study, on 384-well plates with empty edge columns.

    Attributes
    ----------
    name : str
        A short name for tables.
    control_columns : tuple of int or None
        The columns that hold only DMSO; None for 2 and 23.
    interior_controls : int
        The DMSO wells among the compounds of each layout.
    interior_placement : str
        Where they go; see `cytodxrx.simulation.simulated_platemaps`.
    n_layouts : int
        The number of plate layouts.
    plates_per_layout : int
        The replicate plates of each layout.
    """

    name: str
    control_columns: tuple[int, ...] | None = None
    interior_controls: int = 16
    interior_placement: str = "scattered"
    n_layouts: int = 4
    plates_per_layout: int = 2

    def experiment(self, seed: int) -> Experiment:
        """Build the design, with the compounds placed by ``seed``."""
        return simulate_experiment(
            PLATE_FORMAT,
            n_layouts=self.n_layouts,
            plates_per_layout=self.plates_per_layout,
            seed=seed,
            interior_controls=self.interior_controls,
            control_columns=self.control_columns,
            interior_placement=self.interior_placement,
        )


def run_cell(
    parameters: SimulationParameters,
    design: StudyDesign,
    planted: PlantedArtifacts,
    seeds: range,
) -> pd.DataFrame:
    """Run every test on simulated screens of one study cell.

    Parameters
    ----------
    parameters : cytodxrx.calibration.SimulationParameters
        The calibrated screen; its own artifact sizes are replaced by
        ``planted``.
    design : StudyDesign
        The plate design.
    planted : cytodxrx.simulation.PlantedArtifacts
        The artifacts to plant; all 0 for the null.
    seeds : range
        One screen per seed; the seed places the compounds and draws the
        profiles.

    Returns
    -------
    pandas.DataFrame
        One row per screen and test: ``seed``, ``technical_artifact``,
        ``tested``, ``p_value`` and ``found``.
    """
    parameters = dataclasses.replace(parameters, planted=planted)
    rows = []
    for seed in seeds:
        experiment = design.experiment(seed)
        simulated = parameters.simulate(experiment, seed=seed)
        run = run_corrections(
            simulated.profiles,
            experiment,
            simulated.features,
            list(CORRECTION_ORDER),
            cell_count_column="Metadata_Cell_Count",
        )
        rows += [
            {
                "seed": seed,
                "technical_artifact": result.technical_artifact,
                "tested": result.evidence.tested,
                "p_value": result.evidence.p_value,
                "found": found(result.evidence),
            }
            for result in run.results
        ]
    return pd.DataFrame(rows)
