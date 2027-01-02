"""Tests for Polars/pandas table interoperability and Polars apply paths."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from cytodxrx.correction_pipeline import run_corrections
from cytodxrx.design import (
    BarcodeColumns,
    PlatemapColumns,
    build_experiment_design,
)
from cytodxrx.discover import discover_corrections
from cytodxrx.exceptions import ExperimentError
from cytodxrx.experiment import Experiment
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.plan.apply import apply_correction_plan, apply_correction_plan_to_parquet
from cytodxrx.plate import PlateFormat
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_profiles,
    simulated_platemaps,
    write_simulated_experiment,
)
from cytodxrx.tables import as_pandas, as_polars, match_frame_type


def test_table_conversion_helpers() -> None:
    pdf = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]}, index=[10, 20])
    pldf = as_polars(pdf)
    assert isinstance(pldf, pl.DataFrame)
    assert as_polars(pldf) is pldf
    assert as_pandas(pdf) is pdf

    back_pd = match_frame_type(pldf, pdf)
    assert isinstance(back_pd, pd.DataFrame)
    assert back_pd.index.tolist() == [10, 20]

    back_pl = match_frame_type(pldf, pldf)
    assert isinstance(back_pl, pl.DataFrame)


def test_polars_dataframe_accepted_end_to_end(tmp_path: Path) -> None:
    barcodes, platemaps = simulated_platemaps(
        plate_format=PlateFormat(8, 12), n_layouts=2, plates_per_layout=2, seed=0
    )
    design = build_experiment_design(
        pl.from_pandas(barcodes),
        {k: pl.from_pandas(v) for k, v in platemaps.items()},
        96,
        BarcodeColumns("plate", "map"),
        PlatemapColumns("well", "compound", solvent="solvent"),
    )
    experiment = Experiment(PlateFormat(8, 12), design)
    sim = simulate_profiles(
        experiment, PlantedArtifacts(tilt=0.8), n_features=8, seed=0
    )
    pl_profiles = pl.from_pandas(sim.profiles)

    assert experiment.check_profiles(pl_profiles) == sim.features
    run_pl = run_corrections(pl_profiles, experiment, sim.features, ["tilt"])
    run_pd = run_corrections(sim.profiles, experiment, sim.features, ["tilt"])
    np.testing.assert_allclose(
        run_pl.corrected_values, run_pd.corrected_values, atol=1e-12
    )


def test_apply_correction_plan_polars_matches_pandas_and_preserves_order(
    tmp_path: Path,
) -> None:
    exp_path = write_simulated_experiment(tmp_path, PlantedArtifacts(tilt=0.8), seed=3)
    result = discover_corrections(read_experiment_file(exp_path), tmp_path / "out")

    raw_plan = yaml.safe_load(result.plan_path.read_text(encoding="utf-8"))
    for entry in raw_plan["entries"]:
        if entry["status"] == "proposed":
            entry["status"] = "approved"
            if entry.get("identifiability") == "under_assumption":
                entry["acknowledged_assumptions"] = True
    result.plan_path.write_text(
        yaml.safe_dump(raw_plan, sort_keys=False), encoding="utf-8"
    )

    # Shuffle rows and mix non-canonical well names (A1 vs A01)
    profiles = pd.read_parquet(tmp_path / "profiles.parquet")
    shuffled = profiles.sample(frac=1.0, random_state=99).reset_index(drop=True)
    shuffled["Metadata_Row_Id"] = np.arange(len(shuffled))
    shuffled.loc[shuffled["Metadata_Well"] == "A01", "Metadata_Well"] = "A1"

    corr_pd, _ = apply_correction_plan(result.plan_path, shuffled)
    corr_pl, _ = apply_correction_plan(result.plan_path, pl.from_pandas(shuffled))
    assert isinstance(corr_pl, pl.DataFrame)

    in_pq = tmp_path / "shuffled.parquet"
    out_pq = tmp_path / "shuffled_out.parquet"
    shuffled.to_parquet(in_pq, index=False)
    prov = apply_correction_plan_to_parquet(result.plan_path, in_pq, out_pq)
    corr_pq = pd.read_parquet(out_pq)

    assert prov["rows"] == len(shuffled)
    assert corr_pl["Metadata_Row_Id"].to_list() == shuffled["Metadata_Row_Id"].tolist()
    assert corr_pq["Metadata_Row_Id"].tolist() == shuffled["Metadata_Row_Id"].tolist()

    feats = [c for c in profiles.columns if not c.startswith("Metadata_")]
    np.testing.assert_allclose(
        corr_pl.select(feats).to_numpy(), corr_pd[feats].to_numpy(), atol=1e-12
    )
    np.testing.assert_allclose(
        corr_pq[feats].to_numpy(), corr_pd[feats].to_numpy(), atol=1e-12
    )

    # Uncovered plate raises ExperimentError in both Polars paths
    bad = shuffled.copy()
    bad.loc[0, "Metadata_Plate"] = "UNKNOWN_PLATE"
    with pytest.raises(ExperimentError, match="does not cover"):
        apply_correction_plan(result.plan_path, pl.from_pandas(bad))
    bad_pq = tmp_path / "bad.parquet"
    bad.to_parquet(bad_pq, index=False)
    with pytest.raises(ExperimentError, match="does not cover"):
        apply_correction_plan_to_parquet(
            result.plan_path, bad_pq, tmp_path / "bad_out.parquet"
        )
