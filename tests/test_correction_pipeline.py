"""Tests for the controller, with two simple corrections on a real plate design.

The design is the SK-N-AS fixture plate (BR00148919): controls in columns 2 and 24,
compounds in columns 3 to 22. The profile values are made up so the expected shifts
can be worked out by hand.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytodxrx import correction_registry
from cytodxrx.correction import (
    PLATE_SCALED_UNITS,
    Correction,
    CorrectionContext,
    Evidence,
    FittedCorrection,
    build_correction_context,
)
from cytodxrx.correction_pipeline import found, run_corrections
from cytodxrx.exceptions import ExperimentError
from cytodxrx.experiment import Experiment
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_experiment,
    simulate_profiles,
)

DATA = Path(__file__).parent / "data" / "sknas"


class AddOneToControls(Correction):
    """Original units: add 1 to every control well; always found."""

    technical_artifact = "control_column_offset"

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        return Evidence(1.0, 0.0, 0.001, 999, "always")

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        shift = np.where(context.is_control[:, None], 1.0, 0.0) * np.ones(
            values.shape[1]
        )
        return FittedCorrection(shift, np.ones(values.shape[1], dtype=bool))


class RemoveOneScaleUnitFromCompounds(Correction):
    """Plate-scaled units: subtract 1 from every compound well; never found."""

    technical_artifact = "tilt"
    units = PLATE_SCALED_UNITS
    seen_values: np.ndarray | None = None

    def detect(self, values: np.ndarray, context: CorrectionContext) -> Evidence:
        RemoveOneScaleUnitFromCompounds.seen_values = values
        return Evidence(0.0, 0.0, 0.5, 999, "never")

    def fit(self, values: np.ndarray, context: CorrectionContext) -> FittedCorrection:
        shift = np.where(context.is_compound[:, None], -1.0, 0.0) * np.ones(
            values.shape[1]
        )
        return FittedCorrection(shift, np.ones(values.shape[1], dtype=bool))


@pytest.fixture
def toy_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        correction_registry,
        "_REGISTRY",
        {
            "control_column_offset": AddOneToControls,
            "tilt": RemoveOneScaleUnitFromCompounds,
        },
    )
    monkeypatch.setattr(correction_registry, "_load_builtin_corrections", lambda: None)
    return


@pytest.fixture
def experiment(sknas_experiment: Experiment) -> Experiment:
    """The real SK-N-AS plate (see conftest)."""
    return sknas_experiment


def _profiles(experiment: Experiment) -> pd.DataFrame:
    """Feature f is the column number, so the control wells of a plate (columns 2
    and 24, equally many) have median 13 and every deviation is 11: scale 11 * 1.4826.
    Feature g is constant and cannot be scaled; h is not finite in one well."""
    design = experiment.design
    profiles = design[["Metadata_Plate", "Metadata_Well"]].copy()
    profiles["f"] = design["Metadata_Column"].astype(float)
    profiles["g"] = 3.0
    profiles["h"] = 1.0
    profiles.loc[profiles.index[5], "h"] = np.nan
    return profiles


def test_corrections_run_in_order_with_scaled_units(
    toy_registry: None, experiment: Experiment
) -> None:
    profiles = _profiles(experiment)
    run = run_corrections(
        profiles, experiment, ["f", "g", "h"], ["tilt", "control_column_offset"]
    )
    assert [r.technical_artifact for r in run.results] == [
        "control_column_offset",
        "tilt",
    ]
    offset, tilt = run.results
    assert offset.applied
    assert offset.applied_before == ()
    assert not tilt.applied
    assert tilt.applied_before == ("control_column_offset",)
    assert run.finite_features.tolist() == [True, True, False]
    assert run.scaled_features.tolist() == [True, False, False]

    controls = run.context.is_control
    compounds = run.context.is_compound
    empty = run.context.role == "empty"
    # control column offset, original units: +1 on controls for f and g, not h
    assert offset.corrected_features.tolist() == [True, True, False]
    assert np.all(offset.shift[controls][:, :2] == 1.0)
    assert np.all(offset.shift[~controls] == 0.0)
    # tilt, scaled units: -1 scale unit = -(11 * 1.4826) in original units, f only;
    # the scale is fitted after the offset was applied (control median 14, MAD 11)
    assert tilt.corrected_features.tolist() == [True, False, False]
    assert np.allclose(tilt.shift[compounds, 0], -11 * 1.4826)
    assert np.all(tilt.shift[~compounds] == 0.0)
    assert np.all(tilt.shift[empty] == 0.0)
    seen = RemoveOneScaleUnitFromCompounds.seen_values
    column_3 = compounds & (run.context.column == 3)
    assert np.allclose(seen[column_3, 0], (3 - 14) / (11 * 1.4826))
    # only the applied correction changes the values
    assert np.allclose(
        run.corrected_values[controls, 0], run.context.column[controls] + 1
    )
    # h is left out of every correction, and its missing value comes back missing
    assert np.isnan(run.corrected_values[5, 2])
    table = run.correction_table("control_column_offset", run_id="run-1")
    assert list(table.columns[-2:]) == ["f", "g"]
    assert set(table["Metadata_cytodxrx_technical_artifact"]) == {
        "control_column_offset"
    }


def test_the_caller_can_force_a_correction(
    toy_registry: None, experiment: Experiment
) -> None:
    run = run_corrections(
        _profiles(experiment),
        experiment,
        ["f"],
        ["tilt"],
        apply_when=lambda name, _evidence: name == "tilt",
    )
    assert run.result("tilt").applied
    assert run.result("tilt").evidence_after is None


def test_a_run_can_test_every_artifact_again_after_correcting() -> None:
    # A planted tilt and control-column offset are found, corrected, and no
    # longer found on the corrected values.
    experiment = simulate_experiment(seed=2)
    planted = PlantedArtifacts(tilt=1.0, control_column_offset=1.0)
    simulated = simulate_profiles(experiment, planted, seed=2)
    run = run_corrections(
        simulated.profiles,
        experiment,
        simulated.features,
        ["control_column_offset", "tilt"],
        check_after=True,
    )
    for name in ("control_column_offset", "tilt"):
        result = run.result(name)
        assert result.applied
        assert found(result.evidence)
        assert not found(result.evidence_after)


def test_found_needs_a_tested_artifact_below_the_level() -> None:
    assert found(Evidence(1.0, 0.0, 0.005, 199, "x"))
    assert not found(Evidence(1.0, 0.0, 0.02, 199, "x"))
    assert not found(Evidence.untested("no controls"))


def test_profiles_with_a_well_outside_the_design_are_an_error(
    experiment: Experiment,
) -> None:
    profiles = _profiles(experiment)
    profiles["Metadata_Plate"] = "other"
    with pytest.raises(ExperimentError, match="not in the design"):
        build_correction_context(profiles, experiment, ["f"])


def test_unpadded_well_names_are_lined_up(experiment: Experiment) -> None:
    profiles = _profiles(experiment).head(3)
    profiles["Metadata_Well"] = ["A1", "A2", "A3"]
    context = build_correction_context(profiles, experiment, ["f"])
    assert context.well.tolist() == ["A01", "A02", "A03"]
    assert context.role.tolist() == ["empty", "control", "compound"]


def test_an_unknown_artifact_is_an_error() -> None:
    with pytest.raises(KeyError, match="no correction"):
        correction_registry.ordered(["shade"])
