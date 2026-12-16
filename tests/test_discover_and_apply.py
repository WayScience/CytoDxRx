"""End-to-end tests of discover, the correction plan and apply on a simulated
experiment written to files, with a tilt and a cell-count effect planted."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cytodxrx.cli import main
from cytodxrx.discover import discover_corrections
from cytodxrx.exceptions import ExperimentError
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.plan.apply import apply_correction_plan, apply_correction_plan_to_parquet
from cytodxrx.plan.correction_plan import (
    CorrectionPlanError,
    correction_plan_from_dict,
    correction_plan_to_dict,
    read_correction_plan,
)
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment


@pytest.fixture(scope="module")
def discovered(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("experiment")
    experiment = write_simulated_experiment(
        directory, PlantedArtifacts(tilt=0.5, cell_count=1.0), seed=1
    )
    discover_corrections(read_experiment_file(experiment), directory / "out")
    return directory


def _approve_proposed(plan_path: Path) -> None:
    """Approve every proposed entry, as a person who agrees with discover would."""
    plan_path.write_text(
        plan_path.read_text().replace("status: proposed", "status: approved")
    )


def test_discover_writes_the_plan_tables_and_report(discovered: Path) -> None:
    out = discovered / "out"
    plan = read_correction_plan(out / "correction_plan.yaml")
    assert [e.technical_artifact for e in plan.entries] == [
        "control_column_offset",
        "control_interior_offset",
        "cell_count",
        "tilt",
    ]
    status = {e.technical_artifact: e.status for e in plan.entries}
    # by default the cell count is tested and reported, never adjusted
    assert status["cell_count"] == "rejected"
    cell_count = plan.entries[2]
    assert cell_count.found
    assert cell_count.correction_table is None
    assert any("not adjusted" in note for note in cell_count.notes)
    assert status["tilt"] == "proposed"
    assert status["control_interior_offset"] == "rejected"
    tilt = plan.entries[-1]
    assert tilt.identifiability == "under_assumption"
    assert (out / tilt.correction_table["path"]).exists()
    assert (out / "inspection.json").exists()
    report = (out / "report.html").read_text()
    assert "<h1>CytoDxRx report</h1>" in report
    assert report.count("data:image/png;base64") >= 3


def test_the_plan_round_trips(discovered: Path) -> None:
    raw = yaml.safe_load((discovered / "out" / "correction_plan.yaml").read_text())
    assert correction_plan_to_dict(correction_plan_from_dict(raw)) == raw


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw["entries"][0].update(colour="red"), "unknown keys"),
        (lambda raw: raw.update(extra=1), "unknown keys"),
        (lambda raw: raw["entries"][0].update(status="maybe"), "not one of"),
        (lambda raw: raw["entries"].reverse(), "in the order"),
    ],
    ids=["entry key", "plan key", "status", "order"],
)
def test_a_malformed_plan_is_an_error(discovered: Path, change, message: str) -> None:  # noqa: ANN001
    raw = yaml.safe_load((discovered / "out" / "correction_plan.yaml").read_text())
    change(raw)
    with pytest.raises(CorrectionPlanError, match=message):
        correction_plan_from_dict(raw)


def test_a_repeated_key_in_the_plan_is_an_error(
    discovered: Path, tmp_path: Path
) -> None:
    # a YAML reader would keep only the last of two status keys, so a decision
    # written twice could approve what the first line rejected
    text = (discovered / "out" / "correction_plan.yaml").read_text()
    repeated = text.replace(
        "status: rejected", "status: rejected\n  status: approved", 1
    )
    plan_path = tmp_path / "correction_plan.yaml"
    plan_path.write_text(repeated)
    with pytest.raises(CorrectionPlanError, match="'status' is given twice"):
        read_correction_plan(plan_path)


def test_an_inconsistent_approval_is_an_error(discovered: Path) -> None:
    # tilt was fitted after cell_count was applied, so approving tilt without
    # cell_count would apply a table fitted for a different set of corrections
    raw = yaml.safe_load((discovered / "out" / "correction_plan.yaml").read_text())
    for entry in raw["entries"]:
        entry["status"] = (
            "approved" if entry["technical_artifact"] == "tilt" else "rejected"
        )
    with pytest.raises(CorrectionPlanError, match="run discover again"):
        correction_plan_from_dict(raw)


def test_a_not_identifiable_entry_cannot_be_approved(discovered: Path) -> None:
    raw = yaml.safe_load((discovered / "out" / "correction_plan.yaml").read_text())
    raw["entries"][0]["identifiability"] = "not_identifiable"
    raw["entries"][0]["status"] = "approved"
    with pytest.raises(CorrectionPlanError, match="not identifiable"):
        correction_plan_from_dict(raw)


def test_apply_uses_only_approved_entries(discovered: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "corrections").symlink_to(discovered / "out" / "corrections")
    plan_path = out / "correction_plan.yaml"
    plan_path.write_text((discovered / "out" / "correction_plan.yaml").read_text())
    profiles = pd.read_parquet(discovered / "profiles.parquet")
    unchanged, provenance = apply_correction_plan(plan_path, profiles)
    assert provenance["applied"] == []
    pd.testing.assert_frame_equal(unchanged, profiles)

    _approve_proposed(plan_path)
    plan = read_correction_plan(plan_path)
    approved = [e for e in plan.entries if e.status == "approved"]
    corrected, provenance = apply_correction_plan(plan_path, profiles)
    assert [a["technical_artifact"] for a in provenance["applied"]] == [
        e.technical_artifact for e in approved
    ]
    keys = pd.MultiIndex.from_frame(profiles[["Metadata_Plate", "Metadata_Well"]])
    expected = profiles["f00"].to_numpy() + sum(
        pd.read_parquet(out / e.correction_table["path"])
        .set_index(["Metadata_Plate", "Metadata_Well"])["f00"]
        .reindex(keys)
        .to_numpy(dtype=float)
        for e in approved
    )
    assert corrected["f00"].to_numpy() == pytest.approx(expected)


def test_single_cells_are_corrected_like_their_well(
    discovered: Path, tmp_path: Path
) -> None:
    out = discovered / "out"
    plan_path = out / "correction_plan.yaml"
    original = plan_path.read_text()
    try:
        _approve_proposed(plan_path)
        wells = pd.read_parquet(discovered / "profiles.parquet")
        cells = pd.concat(
            [wells, wells.assign(f00=wells["f00"] + 1.0)], ignore_index=True
        )
        cells_path = tmp_path / "cells.parquet"
        cells.to_parquet(cells_path, index=False)
        provenance = apply_correction_plan_to_parquet(
            plan_path, cells_path, tmp_path / "out.parquet", batch_size=100
        )
        corrected_cells = pd.read_parquet(tmp_path / "out.parquet")
        corrected_wells, _ = apply_correction_plan(plan_path, wells)
        n = len(wells)
        assert provenance["rows"] == 2 * n
        assert corrected_cells["f00"].to_numpy()[:n] == pytest.approx(
            corrected_wells["f00"].to_numpy()
        )
        assert corrected_cells["f00"].to_numpy()[n:] == pytest.approx(
            corrected_wells["f00"].to_numpy() + 1.0
        )
        with pytest.raises(ExperimentError, match="does not cover"):
            apply_correction_plan(plan_path, wells.assign(Metadata_Plate="elsewhere"))
    finally:
        plan_path.write_text(original)


def test_apply_to_parquet_refuses_to_overwrite_its_input(
    discovered: Path, tmp_path: Path
) -> None:
    cells_path = tmp_path / "cells.parquet"
    pd.read_parquet(discovered / "profiles.parquet").to_parquet(cells_path)
    before = cells_path.read_bytes()
    with pytest.raises(ValueError, match="is the input file"):
        apply_correction_plan_to_parquet(
            discovered / "out" / "correction_plan.yaml", cells_path, cells_path
        )
    assert cells_path.read_bytes() == before


def test_apply_to_parquet_never_writes_over_an_input_named_like_its_staging(
    discovered: Path, tmp_path: Path
) -> None:
    # The staging file is created exclusively, so an input that happens to be
    # named "<output>.partial" is read, not overwritten or deleted.
    cells_path = tmp_path / "corrected.parquet.partial"
    pd.read_parquet(discovered / "profiles.parquet").to_parquet(cells_path)
    before = cells_path.read_bytes()
    apply_correction_plan_to_parquet(
        discovered / "out" / "correction_plan.yaml",
        cells_path,
        tmp_path / "corrected.parquet",
    )
    assert cells_path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "corrected.parquet",
        "corrected.parquet.partial",
    ]


def test_apply_to_parquet_keeps_fractional_shifts_of_integer_features(
    discovered: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "corrections").symlink_to(discovered / "out" / "corrections")
    plan_path = out / "correction_plan.yaml"
    plan_path.write_text((discovered / "out" / "correction_plan.yaml").read_text())
    _approve_proposed(plan_path)
    wells = pd.read_parquet(discovered / "profiles.parquet")
    wells["f00"] = wells["f00"].round().astype("int64")
    wells_path = tmp_path / "wells.parquet"
    wells.to_parquet(wells_path, index=False)
    apply_correction_plan_to_parquet(
        plan_path, wells_path, tmp_path / "corrected.parquet"
    )
    from_file = pd.read_parquet(tmp_path / "corrected.parquet")
    in_memory, _ = apply_correction_plan(plan_path, wells)
    assert from_file["f00"].dtype == np.float64
    assert from_file["f00"].to_numpy() == pytest.approx(in_memory["f00"].to_numpy())
    assert not np.allclose(from_file["f00"], from_file["f00"].round())
    assert not (tmp_path / "corrected.parquet.partial").exists()


def test_the_command_line_runs_discover_and_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiment = write_simulated_experiment(
        tmp_path, PlantedArtifacts(tilt=0.5), seed=2
    )
    assert (
        main(
            [
                "discover",
                str(experiment),
                "--output-dir",
                str(tmp_path / "out"),
                "--exclude",
                "cell_count",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "tilt" in printed
    assert "cell_count" not in printed
    plan_path = tmp_path / "out" / "correction_plan.yaml"
    plan_path.write_text(
        plan_path.read_text().replace("status: proposed", "status: approved")
    )
    output = tmp_path / "corrected.csv"
    assert (
        main(
            [
                "apply",
                str(plan_path),
                str(tmp_path / "profiles.parquet"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    corrected = pd.read_csv(output)
    original = pd.read_parquet(tmp_path / "profiles.parquet")
    assert list(corrected.columns) == list(original.columns)
    assert not np.allclose(corrected["f00"], original["f00"])
    assert (tmp_path / "corrected.csv.provenance.json").exists()


def test_a_cell_count_mode_must_be_chosen_to_adjust_it(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(
        tmp_path, PlantedArtifacts(cell_count=1.0), seed=1
    )
    experiment.write_text(experiment.read_text() + "cell_count_adjustment: technical\n")
    result = discover_corrections(read_experiment_file(experiment), tmp_path / "out")
    entry = result.plan.entries[2]
    assert entry.technical_artifact == "cell_count"
    assert entry.status == "proposed"
    assert entry.assumptions[0].startswith("the cell count that a well's plate")
    assert any("overlaps with the tilt" in note for note in entry.notes)
    assert result.plan.decision_rules["cell_count_adjustment"] == "technical"
