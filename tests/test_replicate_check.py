"""Tests for the check that corrections keep biology."""

import numpy as np
import pytest

from cytodxrx.correction import CorrectionContext, build_correction_context
from cytodxrx.design import BarcodeColumns, PlatemapColumns, build_experiment_design
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat
from cytodxrx.replicate_check import PAIR_KINDS, replicate_check, well_pairs
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_profiles,
    simulated_platemaps,
)


def _context() -> CorrectionContext:
    # Four plates of three wells: compound x at A01 on P1 and P2 and at A02 on P3,
    # compound y at A01 on P3, a control at A03 on every plate, and the last plate
    # is of another kind of cells.
    plate = np.repeat(["P1", "P2", "P3", "P4"], 3)
    column = np.tile([1, 2, 3], 4)
    compound = np.array(
        ["x", "z", None, "x", "z", None, "y", "x", None, "x", "z", None], dtype=object
    )
    role = np.where(compound == None, "control", "compound")  # noqa: E711
    return CorrectionContext(
        features=("f",),
        plate=plate,
        well=np.array([f"A{c:02d}" for c in column]),
        role=role,
        row=np.zeros(12, dtype=int),
        column=column,
        compound=compound,
        plate_layout=np.ones(12, dtype=int),
        cell_count=np.full(12, np.nan),
        n_rows=1,
        n_columns=3,
        kind=np.array(["a"] * 9 + ["b"] * 3, dtype=object),
    )


def _as_sets(pairs: dict) -> dict[str, set[tuple[int, int]]]:
    return {
        name: {tuple(sorted(pair)) for pair in zip(*pairs[name], strict=True)}
        for name in PAIR_KINDS
    }


def test_pairs_are_sorted_by_what_the_wells_share() -> None:
    # Rows: P1 0-2, P2 3-5, P3 6-8, P4 9-11 (other kind, never paired with a-wells).
    pairs = _as_sets(well_pairs(_context()))
    assert pairs["replicates at other positions"] == {(0, 7), (3, 7)}
    assert pairs["replicates at the same position"] == {(0, 3), (1, 4)}
    assert pairs["other compounds at the same position"] == {
        (0, 6),
        (3, 6),
        (4, 7),
        (1, 7),
    }


@pytest.mark.parametrize("shared_compounds", [False, True])
def test_removing_a_position_effect_frees_wells_that_share_only_a_position(
    shared_compounds: bool,
) -> None:
    # The same screen with and without a planted tilt: removing the tilt is a
    # correction that keeps all biology and removes all position effect. With
    # shared compounds, layouts 1 and 3 hold the compounds of layouts 0 and 2 at
    # other positions.
    plate_format = PlateFormat(8, 12)
    barcodes, platemaps = simulated_platemaps(plate_format, seed=3)
    if shared_compounds:
        for layout, source in (("layout_1", "C00-"), ("layout_3", "C02-")):
            compound = platemaps[layout]["compound"]
            platemaps[layout]["compound"] = compound.str.replace(
                r"^C0\d-", source, regex=True
            )
    design = build_experiment_design(
        barcodes,
        platemaps,
        plate_format,
        BarcodeColumns("plate", "map"),
        PlatemapColumns("well", "compound", solvent="solvent"),
    )
    experiment = Experiment(plate_format=plate_format, design=design)
    options = {"n_features": 30, "seed": 3, "active_fraction": 0.5}
    tilted = simulate_profiles(experiment, PlantedArtifacts(tilt=1.0), **options)
    clean = simulate_profiles(experiment, None, **options)
    features = tilted.features
    context = build_correction_context(tilted.profiles, experiment, features)
    check = replicate_check(
        tilted.profiles[features].to_numpy(),
        clean.profiles[features].to_numpy(),
        context,
        np.ones(len(features), dtype=bool),
    ).set_index("pairs")
    others = check.loc["other compounds at the same position"]
    assert others["median before"] > 0.2
    assert abs(others["median after"]) < 0.05
    same = check.loc["replicates at the same position"]
    assert same["median after"] < same["median before"]
    other_positions = check.loc["replicates at other positions"]
    if shared_compounds:
        assert other_positions["count"] > 0
        assert other_positions["median after"] > other_positions["median before"]
    else:
        assert other_positions["count"] == 0
