"""Real datasets for the large-data tests, found locally or downloaded on request.

The tests in ``tests/test_large_data.py`` run CytoDxRx on real screens. Their data
is too large to keep in the repository, so each dataset is prepared here, in a
cache folder, as an experiment file that `cytodxrx.experiment_file` can read.

- **CPJUMP1 pilot** (public): plates BR00117008 and BR00117009 of the JUMP
  pilot, which share one compound platemap. The profiles (about 7 MB each) come
  from the Cell Painting Gallery and the platemaps from the CPJUMP1 repository.
  They are downloaded only when ``CYTODXRX_LARGE_DATA=1``.
- **Cardiac fibrosis screen** (not yet public): the 44 plates (11 platemaps) of
  the screen, from the cached well medians of its position correction, and the
  five validation plates, from their uncorrected well-level profiles. The
  platemaps come from the profiling repository. Set:

  - ``CYTODXRX_CARDIAC_DIR``: the ``cardiac_fibrosis_rescue_screen_profiling``
    repository (platemaps, and the screen's ``well_medians.parquet``);
  - ``CYTODXRX_CARDIAC_VALIDATION_PROFILES``: the validation plates' uncorrected
    ``bulk_feature_selected.parquet``.

The cache folder is ``CYTODXRX_DATA_DIR``, by default ``~/.cache/cytodxrx``.
"""

import os
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

LARGE_DATA = os.environ.get("CYTODXRX_LARGE_DATA") == "1"
DATA_DIR = Path(
    os.environ.get("CYTODXRX_DATA_DIR", Path.home() / ".cache" / "cytodxrx")
)
# resolved now: the experiment files written below sit in a temporary folder, and
# a relative path in them would be read against that folder
CARDIAC_DIR = Path(os.environ.get("CYTODXRX_CARDIAC_DIR", "/nonexistent")).resolve()
VALIDATION_PROFILES = Path(
    os.environ.get("CYTODXRX_CARDIAC_VALIDATION_PROFILES", "/nonexistent")
).resolve()
SCREEN_WELL_MEDIANS = (
    CARDIAC_DIR
    / "4.image_based_profiling"
    / "3a.position_correction"
    / "well_medians.parquet"
)

CPJUMP1_PLATES = ("BR00117008", "BR00117009")
CPJUMP1_PROFILES = (
    "https://cellpainting-gallery.s3.amazonaws.com/cpg0000-jump-pilot/source_4/"
    "workspace/profiles/2020_11_04_CPJUMP1/{plate}/{plate}.csv.gz"
)
CPJUMP1_PLATEMAPS = (
    "https://raw.githubusercontent.com/jump-cellpainting/"
    "2024_Chandrasekaran_NatureMethods_CPJUMP1/main/metadata/platemaps/"
    "2020_11_04_CPJUMP1/"
)
CPJUMP1_PLATEMAP = "JUMP-Target-1_compound_platemap"


def _fetch(url: str, target: Path) -> Path:
    """Download a file once into the cache; later calls reuse it."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    return target


def _write_experiment_file(folder: Path, contents: dict) -> Path:
    """Write ``experiment.yaml`` in a dataset's folder and return its path."""
    path = folder / "experiment.yaml"
    path.write_text(yaml.safe_dump({"cytodxrx_experiment": 1, **contents}))
    return path


def cpjump1_experiment() -> Path:
    """Download the two CPJUMP1 compound plates and write their experiment file.

    Returns
    -------
    pathlib.Path
        The experiment file. DMSO wells have no ``broad_sample``.
    """
    folder = DATA_DIR / "cpjump1"
    platemaps = folder / "platemaps"
    barcodes = _fetch(
        CPJUMP1_PLATEMAPS + "barcode_platemap.csv", folder / "barcodes.csv"
    )
    platemap_text = _fetch(
        CPJUMP1_PLATEMAPS + f"platemap/{CPJUMP1_PLATEMAP}.txt",
        folder / f"{CPJUMP1_PLATEMAP}.txt",
    )
    platemaps.mkdir(parents=True, exist_ok=True)
    pd.read_csv(platemap_text, sep="\t").to_csv(
        platemaps / f"{CPJUMP1_PLATEMAP}.csv", index=False
    )
    table = pd.read_csv(barcodes)
    table[table["Assay_Plate_Barcode"].isin(CPJUMP1_PLATES)].to_csv(
        folder / "barcode_platemap.csv", index=False
    )
    profiles = []
    for plate in CPJUMP1_PLATES:
        raw = _fetch(CPJUMP1_PROFILES.format(plate=plate), folder / f"{plate}.csv.gz")
        profiles.append(pd.read_csv(raw))
    combined = pd.concat(profiles, ignore_index=True)
    if "Metadata_Plate" not in combined:
        combined["Metadata_Plate"] = combined["Metadata_Assay_Plate_Barcode"]
    metadata = [column for column in combined if column.startswith("Metadata_")]
    features = combined.drop(columns=metadata).select_dtypes("number")
    combined[["Metadata_Plate", "Metadata_Well"]].join(features).to_parquet(
        folder / "profiles.parquet", index=False
    )
    return _write_experiment_file(
        folder,
        {
            "plate_format": 384,
            "barcode_file": "barcode_platemap.csv",
            "platemap_dir": "platemaps",
            "barcode_columns": {
                "plate": "Assay_Plate_Barcode",
                "platemap": "Plate_Map_Name",
            },
            "platemap_columns": {
                "well": "well_position",
                "compound": "broad_sample",
                "solvent": "solvent",
            },
            "profiles": "profiles.parquet",
            "biology_columns": [],
        },
    )


def cardiac_validation_experiment(folder: Path) -> Path:
    """Write the experiment file of the five cardiac validation plates.

    Each plate has its own platemap: failing and nonfailing DMSO in their own
    columns, compounds on failing cells. The cell type is named as biology.

    Parameters
    ----------
    folder : pathlib.Path
        Where to write the barcode table, the experiment file and the profiles.

    Returns
    -------
    pathlib.Path
        The experiment file.
    """
    platemap_dir = (
        CARDIAC_DIR / "5.validation_plate_profiling" / "metadata" / "platemaps"
    )
    profiles = pd.read_parquet(VALIDATION_PROFILES)
    plates = sorted(profiles["Metadata_Plate"].unique())
    pd.DataFrame(
        {"plate": plates, "platemap": [f"{plate}_platemap" for plate in plates]}
    ).to_csv(folder / "barcode_platemap.csv", index=False)
    profiles.drop(
        columns=[
            column
            for column in profiles
            if column.startswith("Metadata_")
            and column not in ("Metadata_Plate", "Metadata_Well")
        ]
    ).to_parquet(folder / "profiles.parquet", index=False)
    return _write_experiment_file(
        folder,
        {
            "plate_format": 96,
            "barcode_file": "barcode_platemap.csv",
            "platemap_dir": str(platemap_dir),
            "barcode_columns": {"plate": "plate", "platemap": "platemap"},
            "platemap_columns": {
                "well": "well_position",
                "compound": "treatment",
                "control_values": ["DMSO"],
            },
            "profiles": "profiles.parquet",
            "biology_columns": ["cell_type"],
        },
    )


def cardiac_screen_experiment(folder: Path) -> Path:
    """Write the experiment file of the 44 plates of the cardiac fibrosis screen.

    The profiles are the screen's cached well medians of normalized single cells.
    DMSO (healthy and failing cells) and TGFRi (failing cells) are the controls;
    the compounds are on failing cells. The cell type is named as biology.

    Parameters
    ----------
    folder : pathlib.Path
        Where to write the experiment file and the profiles.

    Returns
    -------
    pathlib.Path
        The experiment file.
    """
    wells = pd.read_parquet(SCREEN_WELL_MEDIANS)
    metadata = ["plate", "platemap", "well", "treatment", "cell_type", "n"]
    profiles = wells.drop(columns=metadata)
    profiles.insert(0, "Metadata_Cell_Count", wells["n"].to_numpy())
    profiles.insert(0, "Metadata_Well", wells["well"].to_numpy())
    profiles.insert(0, "Metadata_Plate", wells["plate"].astype(str).to_numpy())
    profiles.to_parquet(folder / "profiles.parquet", index=False)
    platemaps = CARDIAC_DIR / "metadata" / "updated_platemaps"
    return _write_experiment_file(
        folder,
        {
            "plate_format": 96,
            "barcode_file": str(platemaps / "updated_barcode_platemap.csv"),
            "platemap_dir": str(platemaps),
            "barcode_columns": {"plate": "plate_barcode", "platemap": "platemap_file"},
            "platemap_columns": {
                "well": "well_position",
                "compound": "treatment",
                "control_values": ["DMSO", "TGFRi"],
            },
            "profiles": "profiles.parquet",
            "cell_count_column": "Metadata_Cell_Count",
            "biology_columns": ["cell_type"],
        },
    )
