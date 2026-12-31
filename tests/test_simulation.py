"""Validation on simulated experiments with planted artifacts.

Each detector must find its artifact when it is planted and stay quiet when nothing
is planted, at about the rate the significance level promises, and each fit must
recover what was planted.
"""

import numpy as np
import pytest

from cytodxrx.correction_pipeline import found, run_corrections
from cytodxrx.decision_rules import SIGNIFICANCE_LEVEL
from cytodxrx.design import BarcodeColumns, PlatemapColumns, build_experiment_design
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_experiment,
    simulate_profiles,
    simulated_platemaps,
)

ALL = ["control_column_offset", "control_interior_offset", "cell_count", "tilt"]
EXPERIMENT = simulate_experiment()
# eight DMSO wells among the compounds of each layout, so the control-to-interior
# offset has controls on both sides to compare
WITH_INTERIOR_CONTROLS = simulate_experiment(interior_controls=8)


def _run(
    planted: PlantedArtifacts,
    seed: int = 1,
    experiment: object = EXPERIMENT,
    **options: object,
):
    simulated = simulate_profiles(experiment, planted, seed=seed)
    run = run_corrections(
        simulated.profiles,
        experiment,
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
    ("artifact", "planted", "experiment"),
    [
        (
            "control_column_offset",
            PlantedArtifacts(control_column_offset=1.0),
            EXPERIMENT,
        ),
        (
            "control_interior_offset",
            PlantedArtifacts(control_interior_offset=2.0),
            WITH_INTERIOR_CONTROLS,
        ),
        ("cell_count", PlantedArtifacts(cell_count=1.0), EXPERIMENT),
        ("tilt", PlantedArtifacts(tilt=0.5), EXPERIMENT),
    ],
    ids=["control_column_offset", "control_interior_offset", "cell_count", "tilt"],
)
def test_a_planted_artifact_is_found(
    artifact: str, planted: PlantedArtifacts, experiment: object
) -> None:
    _, run = _run(planted, experiment=experiment)
    assert found(run.result(artifact).evidence)


def test_without_shared_controls_the_interior_offset_is_left_alone() -> None:
    # Only the compounds sit in the interior, so nothing there holds the outer
    # columns' biology: the offset is not tested and not fitted.
    _, run = _run(PlantedArtifacts(control_interior_offset=2.0))
    result = run.result("control_interior_offset")
    assert not result.evidence.tested
    assert result.shift is None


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
    simulated, run = _run(
        PlantedArtifacts(cell_count=1.0),
        correction_options={"cell_count": {"mode": "observed"}},
    )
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


def test_technical_mode_adjusts_by_position_not_by_a_well_s_own_count() -> None:
    # In technical mode a well's adjustment comes from the count its plate and
    # position predict. Making one compound well toxic (one cell) changes the
    # map only through that one well's vote among all wells at its position, so
    # its own adjustment barely moves; in observed mode it is pushed to the
    # plate's lowest clipped count.
    simulated = simulate_profiles(EXPERIMENT, PlantedArtifacts(cell_count=1.0), seed=1)
    toxic = simulated.profiles.copy()
    compound_rows = np.where(toxic["Metadata_Well"] == "D06")[0]
    toxic.loc[toxic.index[compound_rows[0]], "Metadata_Cell_Count"] = 1.0

    def shift_of_toxic_well(profiles, mode):  # noqa: ANN001
        run = run_corrections(
            profiles,
            EXPERIMENT,
            simulated.features,
            ["cell_count"],
            cell_count_column="Metadata_Cell_Count",
            apply_when=lambda _name, _evidence: True,
            correction_options={"cell_count": {"mode": mode}},
        )
        return run.result("cell_count").shift[compound_rows[0]]

    before = shift_of_toxic_well(simulated.profiles, "technical")
    after = shift_of_toxic_well(toxic, "technical")
    observed_before = shift_of_toxic_well(simulated.profiles, "observed")
    observed_after = shift_of_toxic_well(toxic, "observed")
    technical_change = np.linalg.norm(after - before)
    observed_change = np.linalg.norm(observed_after - observed_before)
    assert technical_change < 0.1 * observed_change


def _experiment_with_named_controls() -> Experiment:
    """The default simulated design, with every control listed as DMSO."""
    barcodes, platemaps = simulated_platemaps(interior_controls=8)
    for platemap in platemaps.values():
        platemap["compound"] = platemap["compound"].fillna("DMSO")
    design = build_experiment_design(
        barcodes,
        platemaps,
        PlateFormat(8, 12),
        BarcodeColumns("plate", "map"),
        PlatemapColumns(
            "well", "compound", solvent="solvent", control_values=("DMSO",)
        ),
    )
    return Experiment(plate_format=PlateFormat(8, 12), design=design)


def _in_use(experiment: Experiment):
    design = experiment.design
    return design[design["Metadata_Role"] != "empty"].reset_index(drop=True)


@pytest.mark.parametrize("dtype", ["object", "string"])
def test_controls_listed_by_name_get_no_compound_effect(dtype: str) -> None:
    # Platemaps that list the vehicle as a treatment ("DMSO" in the compound
    # column) mark controls by that name; with every compound active, the
    # controls must still have no compound effect. The compound column may be
    # of object dtype (a platemap read without pandas' string dtype), whose
    # array pandas 3 hands out read-only, or of string dtype; drawing the
    # effects must write into neither.
    experiment = _experiment_with_named_controls()
    design = experiment.design
    design["Metadata_Compound"] = design["Metadata_Compound"].astype(dtype)
    simulated = simulate_profiles(experiment, active_fraction=1.0, effect_mean=1.0)
    is_control = (_in_use(experiment)["Metadata_Role"] == "control").to_numpy()
    assert is_control.any()
    assert (simulated.truth["compound_effect"][is_control] == 0).all()
    assert (simulated.truth["compound_effect"][~is_control] != 0).all()


def test_controls_listed_by_name_get_the_interior_offset() -> None:
    # The planted control-to-interior offset goes to every well in the columns
    # without compounds (2 and 11), whether its control is listed as DMSO or
    # not, and to no other well.
    experiment = _experiment_with_named_controls()
    planted = PlantedArtifacts(control_interior_offset=2.0)
    artifact = simulate_profiles(experiment, planted).truth["artifact"]
    outer = _in_use(experiment)["Metadata_Column"].isin([2, 11]).to_numpy()
    assert (artifact[outer] != 0).all()
    assert (artifact[~outer] == 0).all()


@pytest.mark.parametrize(
    ("placement", "rows", "columns"),
    [
        ("column", {"A", "B", "C", "D", "E", "F", "G", "H"}, {7}),
        ("edge_rows", {"A", "H"}, None),
    ],
)
def test_interior_controls_can_be_placed_together(
    placement: str, rows: set[str], columns: set[int] | None
) -> None:
    # Eight DMSO wells among the compounds, in the same wells of every layout:
    # filling the middle compound column (7 of 3 to 10), or along the top and
    # bottom rows.
    experiment = simulate_experiment(interior_controls=8, interior_placement=placement)
    design = experiment.design
    interior = design[
        (design["Metadata_Role"] == "control")
        & design["Metadata_Column"].between(3, 10)
    ]
    per_plate = interior.groupby("Metadata_Plate")["Metadata_Well"].apply(frozenset)
    assert per_plate.nunique() == 1
    assert (interior.groupby("Metadata_Plate").size() == 8).all()
    assert set(interior["Metadata_Row"]) <= rows
    if columns is not None:
        assert set(interior["Metadata_Column"]) == columns


def test_a_design_without_control_columns_holds_controls_only_among_compounds() -> None:
    experiment = simulate_experiment(interior_controls=8, control_columns=())
    design = experiment.design[experiment.design["Metadata_Role"] != "empty"]
    assert set(design["Metadata_Column"]) == set(range(2, 12))
    planted = PlantedArtifacts(control_column_offset=3.0)
    assert not simulate_profiles(experiment, planted).truth["artifact"].any()
