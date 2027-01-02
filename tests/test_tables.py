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
    read_platemaps,
)
from cytodxrx.discover import discover_corrections
from cytodxrx.exceptions import ExperimentError
from cytodxrx.experiment import Experiment
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.plan.apply import apply_correction_plan, apply_correction_plan_to_parquet
from cytodxrx.plate import PlateFormat
from cytodxrx.profiles_io import read_profiles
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

    # Shuffle rows and mix non-canonical well names (A2 vs A02)
    profiles = pd.read_parquet(tmp_path / "profiles.parquet")
    shuffled = profiles.sample(frac=1.0, random_state=99).reset_index(drop=True)
    shuffled["Metadata_Row_Id"] = np.arange(len(shuffled))
    a02_mask = shuffled["Metadata_Well"] == "A02"
    assert a02_mask.any(), "expected at least one A02 row in the fixture"
    shuffled.loc[a02_mask, "Metadata_Well"] = "A2"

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


def test_read_profiles_and_platemaps_edge_cases(tmp_path: Path) -> None:
    # 1. Blank lines in barcode and platemap CSVs are skipped
    barcodes_csv = tmp_path / "barcodes.csv"
    barcodes_csv.write_text("plate,map\n\nP1,m1\n\n", encoding="utf-8")
    pm_dir = tmp_path / "platemaps"
    pm_dir.mkdir()
    (pm_dir / "m1.csv").write_text(
        "well,compound,solvent\n\nA02,,DMSO\nA03,drugA,DMSO\n\n", encoding="utf-8"
    )
    barcodes, platemaps = read_platemaps(
        barcodes_csv, pm_dir, BarcodeColumns("plate", "map")
    )
    assert len(barcodes) == 1
    assert len(platemaps["m1"]) == 2
    assert pd.isna(platemaps["m1"].loc[0, "compound"])

    # 2. Stored pandas index columns in Parquet are excluded
    idx_pq = tmp_path / "with_index.parquet"
    pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1"],
            "Metadata_Well": ["A02", "A03"],
            "f": [1.0, 2.0],
        },
        index=pd.Index(["row_a", "row_b"], name="custom_idx"),
    ).to_parquet(idx_pq, index=True)
    loaded_idx = read_profiles([idx_pq])
    assert list(loaded_idx.columns) == ["Metadata_Plate", "Metadata_Well", "f"]

    # 3. Pandas missing-value tokens (NA, nan, NULL) and blank lines in CSV stay numeric
    na_csv = tmp_path / "na_profiles.csv"
    na_csv.write_text(
        "Metadata_Plate,Metadata_Well,f\n\nP1,A02,1.5\nP1,A03,NA\nP1,A04,NULL\nP1,A05,nan\n",
        encoding="utf-8",
    )
    loaded_na = read_profiles([na_csv])
    assert len(loaded_na) == 4
    assert pd.api.types.is_numeric_dtype(loaded_na["f"])
    assert loaded_na["f"].iloc[0] == pytest.approx(1.5)
    assert loaded_na["f"].iloc[1:].isna().all()

    # 4. Fractional value appearing after row 10,000 does not fail schema inference
    big_csv = tmp_path / "late_float.csv"
    lines = (
        ["Metadata_Plate,Metadata_Well,f"]
        + [f"P1,A02,{i}" for i in range(10_005)]
        + ["P1,A02,1.5"]
    )
    big_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded_big = read_profiles([big_csv])
    assert loaded_big["f"].iloc[-1] == pytest.approx(1.5)

    # 5. All-empty feature column in one CSV stays numeric when stacked or alone
    empty_csv = tmp_path / "empty_feat.csv"
    num_csv = tmp_path / "num_feat.csv"
    empty_csv.write_text(
        "Metadata_Plate,Metadata_Well,f\nP1,A02,\nP1,A03,\n", encoding="utf-8"
    )
    num_csv.write_text(
        "Metadata_Plate,Metadata_Well,f\nP2,A02,1.5\nP2,A03,2.5\n", encoding="utf-8"
    )
    alone = read_profiles([empty_csv])
    assert pd.api.types.is_numeric_dtype(alone["f"])
    assert alone["f"].isna().all()
    stacked = read_profiles([empty_csv, num_csv])
    assert pd.api.types.is_numeric_dtype(stacked["f"])
    assert stacked["f"].iloc[:2].isna().all()
    assert stacked["f"].iloc[2:].tolist() == [1.5, 2.5]


def test_polars_apply_collision_free_and_preserves_pandas_metadata(
    tmp_path: Path,
) -> None:
    exp_path = write_simulated_experiment(tmp_path, PlantedArtifacts(tilt=0.8), seed=4)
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

    profiles = pd.read_parquet(tmp_path / "profiles.parquet")
    first_feat = next(c for c in profiles.columns if not c.startswith("Metadata_"))
    profiles["__plate"] = "keep_plate"
    profiles["__well_raw"] = "keep_well"
    profiles[f"__shift_{first_feat}"] = 999.0
    profiles["Metadata_Cell_Id"] = pd.array(
        [9007199254740993 if i == 0 else None for i in range(len(profiles))],
        dtype="Int64",
    )
    profiles.index = pd.RangeIndex(100, 100 + len(profiles))

    corr_pd, _ = apply_correction_plan(result.plan_path, profiles)
    corr_pl, _ = apply_correction_plan(result.plan_path, pl.from_pandas(profiles))
    assert corr_pl["__plate"].to_list() == ["keep_plate"] * len(profiles)
    assert corr_pl["__well_raw"].to_list() == ["keep_well"] * len(profiles)
    np.testing.assert_allclose(
        corr_pl[first_feat].to_numpy(), corr_pd[first_feat].to_numpy(), atol=1e-12
    )

    in_pq = tmp_path / "meta_in.parquet"
    out_pq = tmp_path / "meta_out.parquet"
    profiles.to_parquet(in_pq)
    apply_correction_plan_to_parquet(result.plan_path, in_pq, out_pq)
    corr_pq = pd.read_parquet(out_pq)
    assert str(corr_pq["Metadata_Cell_Id"].dtype) == "Int64"
    assert corr_pq["Metadata_Cell_Id"].iloc[0] == 9007199254740993
    assert pd.isna(corr_pq["Metadata_Cell_Id"].iloc[1])
    assert corr_pq.index.tolist() == profiles.index.tolist()
    assert corr_pq["__plate"].tolist() == ["keep_plate"] * len(profiles)
    np.testing.assert_allclose(
        corr_pq[first_feat].to_numpy(), corr_pd[first_feat].to_numpy(), atol=1e-12
    )
