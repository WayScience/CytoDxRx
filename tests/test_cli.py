"""Tests for the command line interface."""

from pathlib import Path

import pandas as pd
import pytest

from cytodxrx import __version__
from cytodxrx.cli import main
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--version"])
    assert exited.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_inspect_writes_default_output_next_to_experiment(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(tmp_path, PlantedArtifacts(), seed=0)
    assert main(["inspect", str(experiment)]) == 0
    assert (tmp_path / "inspection.json").is_file()


def test_discover_default_output_dir_and_include(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(tmp_path, PlantedArtifacts(), seed=0)
    assert main(["discover", str(experiment), "--include", "tilt"]) == 0
    plans = list((tmp_path / "cytodxrx").glob("*/correction_plan.yaml"))
    assert len(plans) == 1
    assert "status: proposed" in plans[0].read_text(encoding="utf-8")


def test_apply_rejects_unsupported_output_extension(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(tmp_path, PlantedArtifacts(), seed=0)
    assert (
        main(["discover", str(experiment), "--output-dir", str(tmp_path / "out")]) == 0
    )
    (plan_path,) = (tmp_path / "out").glob("*/correction_plan.yaml")
    with pytest.raises(ValueError, match=r"must be a \.parquet, \.csv or \.csv\.gz"):
        main(
            [
                "apply",
                str(plan_path),
                str(tmp_path / "profiles.parquet"),
                "--output",
                str(tmp_path / "corrected.xlsx"),
            ]
        )


def test_apply_refuses_to_overwrite_csv_input(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(tmp_path, PlantedArtifacts(), seed=0)
    assert (
        main(["discover", str(experiment), "--output-dir", str(tmp_path / "out")]) == 0
    )
    (plan_path,) = (tmp_path / "out").glob("*/correction_plan.yaml")
    csv_profiles = tmp_path / "profiles.csv"
    pd.read_parquet(tmp_path / "profiles.parquet").to_csv(csv_profiles, index=False)
    with pytest.raises(ValueError, match="is the input file"):
        main(
            ["apply", str(plan_path), str(csv_profiles), "--output", str(csv_profiles)]
        )


def test_apply_creates_missing_parent_directory(tmp_path: Path) -> None:
    experiment = write_simulated_experiment(tmp_path, PlantedArtifacts(), seed=0)
    assert (
        main(["discover", str(experiment), "--output-dir", str(tmp_path / "out")]) == 0
    )
    (plan_path,) = (tmp_path / "out").glob("*/correction_plan.yaml")
    nested = tmp_path / "nested" / "dir" / "corrected.parquet"
    assert (
        main(
            [
                "apply",
                str(plan_path),
                str(tmp_path / "profiles.parquet"),
                "--output",
                str(nested),
            ]
        )
        == 0
    )
    assert nested.is_file()
    assert Path(f"{nested}.provenance.json").is_file()
