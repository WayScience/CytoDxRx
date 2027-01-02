"""End-to-end tests of discover, the correction plan and apply on a simulated
experiment written to files, with a tilt and a cell-count effect planted."""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import yaml

import cytodxrx.discover
import cytodxrx.plan.apply
from cytodxrx.cli import main
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.discover import discover_corrections
from cytodxrx.exceptions import ExperimentError
from cytodxrx.experiment_file import (
    ExperimentFileError,
    read_experiment_file,
    select_features,
)
from cytodxrx.plan.apply import apply_correction_plan, apply_correction_plan_to_parquet
from cytodxrx.plan.correction_plan import (
    CorrectionPlanError,
    check_correction_plan,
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


def _run(discovered: Path) -> Path:
    """Return the folder of the one run in the experiment's output folder."""
    (run_dir,) = (discovered / "out").iterdir()
    return run_dir


def _approve_proposed(plan_path: Path) -> None:
    """Approve every proposed entry, as a person who agrees with discover would."""
    text = plan_path.read_text(encoding="utf-8")
    text = text.replace("status: proposed", "status: approved")
    text = text.replace(
        "acknowledged_assumptions: false", "acknowledged_assumptions: true"
    )
    plan_path.write_text(text, encoding="utf-8")


def test_discover_writes_the_plan_tables_and_report(discovered: Path) -> None:
    out = _run(discovered)
    assert out.name == read_correction_plan(out / "correction_plan.yaml").run_id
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
    # the checks after correcting: every test again, and pairs of wells
    assert "<h2>Checks after correcting</h2>" in report
    assert "Tests on the corrected values" in report
    assert "other compounds at the same position" in report
    # the report, the plan and the tables are of one run
    assert plan.run_id
    assert f"Run <code>{plan.run_id}</code>" in report
    assert tilt.correction_table["path"] == "corrections/tilt.parquet"
    assert not list(out.glob("*.partial"))


def _report_run_id(report: Path) -> str:
    text = report.read_text()
    return text.split("Run <code>", 1)[1].split("</code>", 1)[0]


def test_a_rerun_leaves_an_approved_plan_as_it_was(tmp_path: Path) -> None:
    # A person approves the first run's plan; discover runs again into the same
    # output folder. The second run gets a folder of its own, and the first
    # run's files, the edited plan among them, are unchanged and still apply.
    experiment = write_simulated_experiment(
        tmp_path, PlantedArtifacts(tilt=0.5), seed=2
    )
    out = tmp_path / "out"
    first = discover_corrections(read_experiment_file(experiment), out)
    _approve_proposed(first.plan_path)
    before = {p: p.read_bytes() for p in first.run_dir.rglob("*") if p.is_file()}
    second = discover_corrections(read_experiment_file(experiment), out)
    assert second.run_dir != first.run_dir
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [first.plan.run_id, second.plan.run_id]
    )
    after = {p: p.read_bytes() for p in first.run_dir.rglob("*") if p.is_file()}
    assert after == before
    assert _report_run_id(second.run_dir / "report.html") == second.plan.run_id
    _, provenance = apply_correction_plan(
        first.plan_path, pd.read_parquet(tmp_path / "profiles.parquet")
    )
    assert provenance["run_id"] == first.plan.run_id
    assert provenance["applied"]


@pytest.mark.parametrize(
    "interrupted", ["write_report", "write_inspection", "write_correction_plan"]
)
def test_a_run_that_stops_early_leaves_no_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: str
) -> None:
    # The plan is written last, so a run folder without one is a run that
    # stopped early, and nothing can be approved from it.
    experiment = write_simulated_experiment(
        tmp_path, PlantedArtifacts(tilt=0.5), seed=2
    )

    def stop(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cytodxrx.discover, interrupted, stop)
    with pytest.raises(KeyboardInterrupt):
        discover_corrections(read_experiment_file(experiment), tmp_path / "out")
    (run_dir,) = (tmp_path / "out").iterdir()
    assert not (run_dir / "correction_plan.yaml").exists()


def test_a_run_that_fits_no_table_writes_its_plan(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(
        tmp_path, PlantedArtifacts(tilt=0.5), seed=2
    )
    result = discover_corrections(
        read_experiment_file(experiment),
        tmp_path / "out",
        exclude=tuple(CORRECTION_ORDER),
    )
    assert result.plan.entries == []
    assert read_correction_plan(result.plan_path).run_id == result.plan.run_id
    assert not (result.run_dir / "corrections").exists()


def test_a_version_1_plan_is_still_read(discovered: Path) -> None:
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
    assert raw["cytodxrx_plan"] == 3
    del raw["run_id"]
    with pytest.raises(CorrectionPlanError, match="missing"):
        correction_plan_from_dict(raw)
    raw.pop("input_fingerprint")
    raw.pop("plan_integrity_sha256")
    for entry in raw["entries"]:
        entry.pop("acknowledged_assumptions")
    raw["cytodxrx_plan"] = 1
    plan = correction_plan_from_dict(raw)
    assert plan.run_id is None
    assert correction_plan_to_dict(plan) == raw


def test_the_plan_round_trips(discovered: Path) -> None:
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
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
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
    change(raw)
    with pytest.raises(CorrectionPlanError, match=message):
        correction_plan_from_dict(raw)


def test_a_repeated_key_in_the_plan_is_an_error(
    discovered: Path, tmp_path: Path
) -> None:
    # a YAML reader would keep only the last of two status keys, so a decision
    # written twice could approve what the first line rejected
    text = (_run(discovered) / "correction_plan.yaml").read_text()
    repeated = text.replace(
        "status: rejected", "status: rejected\n  status: approved", 1
    )
    plan_path = tmp_path / "correction_plan.yaml"
    plan_path.write_text(repeated)
    with pytest.raises(CorrectionPlanError, match="'status' is given twice"):
        read_correction_plan(plan_path)


def test_an_inconsistent_approval_is_an_error(discovered: Path) -> None:
    # tilt was fitted after control_column_offset was applied, so approving tilt
    # without it would apply a table fitted for a different set of corrections
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
    for entry in raw["entries"]:
        entry["status"] = (
            "approved" if entry["technical_artifact"] == "tilt" else "rejected"
        )
        entry["acknowledged_assumptions"] = True
    with pytest.raises(CorrectionPlanError, match="run discover again"):
        correction_plan_from_dict(raw)


def test_a_not_identifiable_entry_cannot_be_approved(discovered: Path) -> None:
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
    not_identifiable = next(
        entry
        for entry in raw["entries"]
        if entry["identifiability"] == "not_identifiable"
    )
    not_identifiable["status"] = "approved"
    with pytest.raises(CorrectionPlanError, match="not identifiable"):
        correction_plan_from_dict(raw)


def test_apply_uses_only_approved_entries(discovered: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "corrections").symlink_to(_run(discovered) / "corrections")
    plan_path = out / "correction_plan.yaml"
    plan_path.write_text((_run(discovered) / "correction_plan.yaml").read_text())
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


def _apply_in_memory(plan_path: Path, profiles_path: Path, tmp_path: Path) -> dict:
    return apply_correction_plan(plan_path, pd.read_parquet(profiles_path))[1]


def _apply_to_parquet(plan_path: Path, profiles_path: Path, tmp_path: Path) -> dict:
    return apply_correction_plan_to_parquet(
        plan_path, profiles_path, tmp_path / "corrected.parquet"
    )


@pytest.mark.parametrize("apply", [_apply_in_memory, _apply_to_parquet])
def test_the_provenance_records_the_plan_that_was_applied(
    discovered: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    apply: Callable[[Path, Path, Path], dict],
) -> None:
    # The plan is edited while apply reads its tables. The provenance must
    # record the checksum of the plan that was applied, not of the edited file.
    out = tmp_path / "out"
    out.mkdir()
    (out / "corrections").symlink_to(_run(discovered) / "corrections")
    plan_path = out / "correction_plan.yaml"
    plan_path.write_text((_run(discovered) / "correction_plan.yaml").read_text())
    _approve_proposed(plan_path)
    applied = plan_path.read_bytes()
    plan = read_correction_plan(plan_path)
    approved = [entry.technical_artifact for entry in plan.approved()]
    assert approved
    read_table = cytodxrx.plan.apply.read_correction_table

    def read_while_edited(*args: object, **kwargs: object) -> pd.DataFrame:
        plan_path.write_text(
            plan_path.read_text().replace("status: approved", "status: rejected")
        )
        return read_table(*args, **kwargs)

    monkeypatch.setattr(cytodxrx.plan.apply, "read_correction_table", read_while_edited)
    provenance = apply(plan_path, discovered / "profiles.parquet", tmp_path)
    assert plan_path.read_bytes() != applied
    assert provenance["correction_plan_sha256"] == hashlib.sha256(applied).hexdigest()
    assert [a["technical_artifact"] for a in provenance["applied"]] == approved


def test_single_cells_are_corrected_like_their_well(
    discovered: Path, tmp_path: Path
) -> None:
    out = _run(discovered)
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
            _run(discovered) / "correction_plan.yaml", cells_path, cells_path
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
        _run(discovered) / "correction_plan.yaml",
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
    (out / "corrections").symlink_to(_run(discovered) / "corrections")
    plan_path = out / "correction_plan.yaml"
    plan_path.write_text((_run(discovered) / "correction_plan.yaml").read_text())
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
    (plan_path,) = (tmp_path / "out").glob("*/correction_plan.yaml")
    assert str(plan_path) in printed
    _approve_proposed(plan_path)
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


@pytest.mark.parametrize("name", ["corrected.csv", "corrected.csv.gz"])
def test_apply_writes_the_output_its_name_asks_for(
    discovered: Path, tmp_path: Path, name: str
) -> None:
    # pandas picks the compression from the name, and a rerun keeps the
    # permissions that were given to the output and its provenance
    output = tmp_path / name
    sidecar = Path(f"{output}.provenance.json")
    plan_path = _run(discovered) / "correction_plan.yaml"
    command = ["apply", str(plan_path), str(discovered / "profiles.parquet")]
    assert main([*command, "--output", str(output)]) == 0
    output.chmod(0o640)
    sidecar.chmod(0o604)
    assert main([*command, "--output", str(output)]) == 0
    assert (output.read_bytes()[:2] == b"\x1f\x8b") == name.endswith(".gz")
    pd.testing.assert_frame_equal(
        pd.read_csv(output), pd.read_parquet(discovered / "profiles.parquet")
    )
    assert output.stat().st_mode & 0o777 == 0o640
    assert sidecar.stat().st_mode & 0o777 == 0o604
    assert sorted(p.name for p in tmp_path.iterdir()) == [name, sidecar.name]


def _apply_parquet_in_python(plan_path: Path, profiles: Path, output: Path) -> None:
    apply_correction_plan_to_parquet(plan_path, profiles, output)


def _apply_parquet_on_the_command_line(
    plan_path: Path, profiles: Path, output: Path
) -> None:
    assert main(["apply", str(plan_path), str(profiles), "--output", str(output)]) == 0


@pytest.mark.parametrize(
    "apply", [_apply_parquet_in_python, _apply_parquet_on_the_command_line]
)
def test_a_read_only_output_is_replaced_and_stays_read_only(
    discovered: Path, tmp_path: Path, apply: Callable[[Path, Path, Path], None]
) -> None:
    # The folder lets the output be replaced, so a read-only output and its
    # provenance are written anew, and keep their permissions.
    output = tmp_path / "corrected.parquet"
    sidecar = Path(f"{output}.provenance.json")
    plan_path = _run(discovered) / "correction_plan.yaml"
    profiles = discovered / "profiles.parquet"
    _apply_parquet_on_the_command_line(plan_path, profiles, output)
    output.write_bytes(b"stale")
    output.chmod(0o444)
    sidecar.chmod(0o444)
    apply(plan_path, profiles, output)
    pd.testing.assert_frame_equal(pd.read_parquet(output), pd.read_parquet(profiles))
    assert output.stat().st_mode & 0o777 == 0o444
    assert sidecar.stat().st_mode & 0o777 == 0o444


def _fail_on_dumps(*args: object, **kwargs: object) -> str:
    raise OSError("disk full")


_replace = os.replace


def _fail_on_provenance_move(source: object, target: object) -> None:
    if str(target).endswith(".provenance.json"):
        raise OSError("disk full")
    _replace(source, target)


@pytest.mark.parametrize(
    ("module", "name", "failure", "published"),
    [
        (json, "dumps", _fail_on_dumps, False),
        (os, "replace", _fail_on_provenance_move, True),
    ],
    ids=["provenance not written", "provenance not moved"],
)
def test_an_interrupted_apply_never_leaves_output_beside_old_provenance(  # noqa: PLR0917
    discovered: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    name: str,
    failure: Callable[..., object],
    published: bool,
) -> None:
    # A first apply writes the uncorrected profiles and their provenance; a
    # second apply, of an approved plan, fails part way. The output must keep
    # its own provenance, or have none, never the provenance of the first.
    out = tmp_path / "out"
    out.mkdir()
    (out / "corrections").symlink_to(_run(discovered) / "corrections")
    plan_path = out / "correction_plan.yaml"
    plan_path.write_text((_run(discovered) / "correction_plan.yaml").read_text())
    output = tmp_path / "corrected.csv"
    command = ["apply", str(plan_path), str(discovered / "profiles.parquet")]
    assert main([*command, "--output", str(output)]) == 0
    first = (output.read_bytes(), Path(f"{output}.provenance.json").read_bytes())

    _approve_proposed(plan_path)
    monkeypatch.setattr(module, name, failure)
    with pytest.raises(OSError, match="disk full"):
        main([*command, "--output", str(output)])
    monkeypatch.undo()

    sidecar = Path(f"{output}.provenance.json")
    if published:
        assert output.read_bytes() != first[0]
        assert not sidecar.exists()
    else:
        assert (output.read_bytes(), sidecar.read_bytes()) == first
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["out", output.name] + ([sidecar.name] if not published else [])
    )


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


def test_apply_rejects_table_path_outside_plan_directory(
    discovered: Path, tmp_path: Path
) -> None:
    # On a version 2 plan (no integrity hash), apply itself blocks ../ traversal.
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
    raw["cytodxrx_plan"] = 2
    raw.pop("input_fingerprint")
    raw.pop("plan_integrity_sha256")
    for entry in raw["entries"]:
        entry.pop("acknowledged_assumptions")
        if entry["status"] == "proposed":
            entry["status"] = "approved"
            if entry["technical_artifact"] == "control_column_offset":
                entry["correction_table"]["path"] = "../escape.parquet"
    plan_path = tmp_path / "v2_plan.yaml"
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    profiles = pd.read_parquet(discovered / "profiles.parquet")
    with pytest.raises(ExperimentError, match="points outside"):
        apply_correction_plan(plan_path, profiles)


def test_v3_plan_requires_assumption_acknowledgement_and_integrity(
    discovered: Path,
) -> None:
    raw = yaml.safe_load((_run(discovered) / "correction_plan.yaml").read_text())
    assert raw["cytodxrx_plan"] == 3
    assert set(raw["input_fingerprint"]) == {
        "experiment_file",
        "barcode_file",
        "platemaps",
        "profiles",
    }
    # Approving an under_assumption entry without acknowledging assumptions fails.
    for entry in raw["entries"]:
        if entry["status"] == "proposed":
            entry["status"] = "approved"
    with pytest.raises(CorrectionPlanError, match="acknowledged_assumptions"):
        correction_plan_from_dict(raw)

    # Acknowledging assumptions allows approval.
    for entry in raw["entries"]:
        if entry["status"] == "approved":
            entry["acknowledged_assumptions"] = True
    plan = correction_plan_from_dict(raw)
    assert correction_plan_to_dict(plan)["cytodxrx_plan"] == 3

    # Modifying any non-review field fails the integrity hash.
    raw["entries"][0]["identifiability"] = "by_design"
    raw["entries"][0]["notes"].append("tampered")
    with pytest.raises(CorrectionPlanError, match="integrity check failed"):
        correction_plan_from_dict(raw)

    # A programmatically constructed plan with v3 fields must have a run_id.
    plan.run_id = None
    with pytest.raises(CorrectionPlanError, match="requires run_id"):
        check_correction_plan(plan)


def test_plan_rejects_bool_version_and_scalar_lists(
    discovered: Path, tmp_path: Path
) -> None:
    original = (_run(discovered) / "correction_plan.yaml").read_text(encoding="utf-8")
    plan_path = tmp_path / "bad_plan.yaml"
    plan_path.write_text(
        original.replace("cytodxrx_plan: 3", "cytodxrx_plan: true"), encoding="utf-8"
    )
    with pytest.raises(CorrectionPlanError, match="version"):
        read_correction_plan(plan_path)
    plan_path.write_text(
        original.replace("notes: []", "notes: a-plain-string"), encoding="utf-8"
    )
    with pytest.raises(CorrectionPlanError, match="must be a list"):
        read_correction_plan(plan_path)


def test_select_features_include_and_exclude_globs() -> None:
    available = [
        "Cells_AreaShape_Area",
        "Cells_AreaShape_Center_X",
        "Cells_Location_Center_X",
        "Nuclei_Intensity_Mean",
        "Nuclei_Neighbors_FirstClosestObjectNumber",
    ]
    kept = select_features(
        available,
        include=["Cells_*", "Nuclei_*"],
        exclude=["*_Location_*", "*_AreaShape_Center_*", "*ObjectNumber"],
    )
    assert kept == ["Cells_AreaShape_Area", "Nuclei_Intensity_Mean"]

    with pytest.raises(ExperimentError, match="matched no profile columns"):
        select_features(available, include=["DoesNotExist_*"])

    with pytest.raises(ExperimentError, match="no features remain"):
        select_features(available, exclude=["*"])

    # Non-CellProfiler and literal bracketed feature names (e.g., deep embeddings)
    embeddings = ["emb[0]", "emb[1]", "qc_score"]
    assert select_features(embeddings, include=["emb[0]", "qc_score"]) == [
        "emb[0]",
        "qc_score",
    ]
    assert select_features(embeddings, exclude=["emb[0]"]) == ["emb[1]", "qc_score"]


def test_experiment_file_validates_feature_patterns(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(tmp_path, PlantedArtifacts(), seed=0)
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        experiment.read_text(encoding="utf-8") + "exclude_features: f00\n",
        encoding="utf-8",
    )
    with pytest.raises(ExperimentFileError, match="must be a list"):
        read_experiment_file(bad)

    bad.write_text(
        experiment.read_text(encoding="utf-8") + 'features: [""]\n',
        encoding="utf-8",
    )
    with pytest.raises(ExperimentFileError, match="non-empty strings"):
        read_experiment_file(bad)


def test_discover_and_apply_leave_excluded_features_untouched(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(
        tmp_path, PlantedArtifacts(tilt=0.8), seed=2
    )
    experiment.write_text(
        experiment.read_text(encoding="utf-8")
        + "features: ['f0*', 'f1*']\n"
        + "exclude_features: ['f00', 'f1*']\n",
        encoding="utf-8",
    )
    exp_file = read_experiment_file(experiment)
    assert exp_file.features == ("f0*", "f1*")
    assert exp_file.exclude_features == ("f00", "f1*")

    result = discover_corrections(exp_file, tmp_path / "out")
    expected_selected = [f"f0{i}" for i in range(1, 10)]
    assert result.plan.experiment["features"] == len(expected_selected)
    assert result.plan.decision_rules["features"] == ["f0*", "f1*"]
    assert result.plan.decision_rules["exclude_features"] == ["f00", "f1*"]

    # Approve proposed entries and apply to both DataFrame and Parquet
    raw_plan = yaml.safe_load(result.plan_path.read_text(encoding="utf-8"))
    for entry in raw_plan["entries"]:
        if entry["status"] == "proposed":
            entry["status"] = "approved"
            if entry["identifiability"] == "under_assumption":
                entry["acknowledged_assumptions"] = True
    result.plan_path.write_text(
        yaml.safe_dump(raw_plan, sort_keys=False), encoding="utf-8"
    )

    profiles = pd.read_parquet(tmp_path / "profiles.parquet")
    corrected, _ = apply_correction_plan(result.plan_path, profiles)
    out_parquet = tmp_path / "corrected.parquet"
    apply_correction_plan_to_parquet(
        result.plan_path, tmp_path / "profiles.parquet", out_parquet
    )
    corrected_pq = pd.read_parquet(out_parquet)

    untouched = ["f00"] + [f"f{i:02d}" for i in range(10, 30)]
    for col in untouched:
        assert np.array_equal(corrected[col].to_numpy(), profiles[col].to_numpy())
        assert np.array_equal(corrected_pq[col].to_numpy(), profiles[col].to_numpy())
    assert any(
        not np.allclose(corrected[col].to_numpy(), profiles[col].to_numpy())
        for col in expected_selected
    )
