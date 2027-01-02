<picture>
  <source media="(prefers-color-scheme: dark)" srcset="logo/with-text-for-dark-bg.svg">
  <img alt="CytoDxRx" height="120" src="logo/with-text-for-light-bg.svg">
</picture>

**Diagnose and correct technical plate artifacts in image-based profiles — without silently erasing biology.**

A well's morphological profile reflects where it sat on the plate and how many cells grew in it, not only what perturbation it received.
CytoDxRx inspects your plate design first, tests for technical artifacts with permutation tests, and proposes corrections **only** for artifacts your design can separate from biology.
Anything confounded with biology is reported, never silently adjusted.

<!-- overview-gif-start -->

![CytoDxRx inspects the plate design, discovers artifacts, has a person review each correction, and applies the approved ones](docs/_static/overview.gif)

<!-- overview-gif-end -->

______________________________________________________________________

## Where it fits in the cytomining pipeline

CytoDxRx sits inside the [pycytominer](https://github.com/cytomining/pycytominer) profiling workflow — **after** feature extraction, [CytoTable](https://github.com/cytomining/CytoTable) harmonization, [coSMicQC](https://github.com/WayScience/coSMicQC) single-cell QC, well aggregation, and multi-plate feature hygiene (`drop_na_columns`, `blocklist`, `frequency_threshold`), and **before** plate normalization and statistical feature selection (`variance_threshold`, `correlation_threshold`).

![CytoDxRx in the cytomining pipeline](docs/_static/fig1_cytomining_pipeline.png)

CytoDxRx operates across a **multi-plate, multi-layout screen** on **un-normalized well-level profiles**, fitting one constant additive shift per `(Plate, Well, Feature)` in original units.
Because every cell in a well receives the same shift, the same approved plan applies identically to **well-level or single-cell Parquet files**, guaranteeing exact median equivariance (`median(x + Δ) = median(x) + Δ`).

## How it works

Four transparent steps with a human in the loop:

![How CytoDxRx works](docs/_static/fig2_cytodxrx_workflow.png)

1. **`cytodxrx inspect`** — Reads only the platemaps to classify each artifact as `by_design`, `under_assumption`, or `not_identifiable` before touching any feature values.
1. **`cytodxrx discover`** — Runs permutation tests on separable artifacts, fits detected shifts sequentially, and writes `report.html`, `correction_plan.yaml`, and per-well shift tables (`.parquet`).
1. **Human review gate** — Review `report.html` (plate heatmaps, p-values, replicate correlation), approve desired entries in `correction_plan.yaml`, and explicitly set `acknowledged_assumptions: true` for any `under_assumption` entry. `not_identifiable` entries cannot be approved.
1. **`cytodxrx apply`** — Verifies plan and table checksums, applies the combined shifts to well-level or single-cell profiles, and writes a `.provenance.json` audit record.

## Statistical corrections

CytoDxRx tests and fits up to four technical artifacts sequentially in internal MAD plate-scaled units, then unscales approved shifts back to original units:

![CytoDxRx sequential statistical correction pipeline](docs/_static/fig3_statistical_corrections.png)

| Step | Artifact                  | What it removes                                                        |
| ---- | ------------------------- | ---------------------------------------------------------------------- |
| 1    | `control_column_offset`   | Baseline shifts between control-only columns on the same plate         |
| 2    | `control_interior_offset` | Offset between outer controls and interior (column or random) controls |
| 3    | `cell_count` (optional)   | Technical seeding/confluence drift while preserving cytotoxicity       |
| 4    | `tilt`                    | Smooth 2D row-plus-column spatial gradient shared across plate layouts |

See [docs/statistics.md](docs/statistics.md) for full derivations and citations, or view the [combined 3-panel overview figure (Panels A–C)](docs/_static/fig_overview_panels_abc.png).

## Install

Requires Python 3.11–3.14:

```bash
pip install cytodxrx
```

Or install from source with [uv](https://docs.astral.sh/uv/) for development:

```bash
git clone https://github.com/WayScience/CytoDxRx
cd CytoDxRx
uv sync
```

## Quickstart

If you installed from a source checkout with `uv`, prefix the `python` and `cytodxrx` commands below with `uv run`.

Simulate an eight-plate 96-well screen (four layouts, two replicate plates each, DMSO controls in columns 2 and 11, compounds in columns 3–10, and a planted row-plus-column tilt):

```bash
python -c '
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment
print(write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5)))
'
```

Run the four steps from the CLI:

```bash
# 1. Inspect the plate design (platemaps only)
cytodxrx inspect demo/experiment.yaml

# 2. Discover artifacts (writes demo/out/<run_id>/)
cytodxrx discover demo/experiment.yaml --output-dir demo/out

# 3. Review demo/out/<run_id>/report.html, then edit correction_plan.yaml:
#    change "status: proposed" -> "status: approved" (and set
#    "acknowledged_assumptions: true" for any under_assumption entry).
plan=$(ls demo/out/*/correction_plan.yaml | tail -n 1)

# 4. Apply approved shifts to well-level or single-cell profiles
cytodxrx apply "$plan" demo/profiles.parquet --output demo/corrected.parquet
cytodxrx apply "$plan" cells.parquet --output cells_corrected.parquet
```

### From Python

```python
from cytodxrx.discover import discover_corrections
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import describe_inspection, inspect_experiment
from cytodxrx.plan.apply import apply_correction_plan
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment

experiment_path = write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5))
experiment = read_experiment_file(experiment_path)

# 1. Inspect design separability
print(describe_inspection(inspect_experiment(experiment)))

# 2. Discover & fit artifacts (writes report.html, correction_plan.yaml, and tables)
result = discover_corrections(experiment, "demo/out")

# 3. Review report.html and approve entries in result.plan_path

# 4. Apply approved corrections to well-level or single-cell profiles
corrected_wells, provenance = apply_correction_plan(result.plan_path, result.profiles)
cells = result.profiles.loc[result.profiles.index.repeat(3)]
corrected_cells, provenance = apply_correction_plan(result.plan_path, cells)
```

## Run on your own screen

Point an `experiment.yaml` file at your barcode table, platemap CSVs, and un-normalized well-level profiles (`.parquet`, `.csv`, or `.csv.gz` with `Metadata_Plate` and `Metadata_Well`):

```yaml
cytodxrx_experiment: 1
plate_format: 384                  # 96, 384, 1536, or [rows, columns]
barcode_file: barcode_platemap.csv
platemap_dir: platemaps
barcode_columns: {plate: Plate_Barcode, platemap: File_Name}
platemap_columns:
  well: Well_Position
  compound: Compound_Id
  solvent: Solvent                 # optional
  control_values: [DMSO]           # optional; exact case-sensitive match
profiles: profiles/*.parquet       # single file, list, or glob
cell_count_column: Metadata_Cell_Count  # optional
cell_count_adjustment: none        # none (default), technical, or observed
features: null                     # optional: feature names or glob patterns to include
exclude_features:                  # optional: feature names or glob patterns to leave untouched
  - "*_Location_*"
  - "*_AreaShape_Center_*"
  - "*ObjectNumber"
```

Then run `cytodxrx inspect experiment.yaml`, `cytodxrx discover experiment.yaml`, review `report.html` and `correction_plan.yaml`, and run `cytodxrx apply`.

## Documentation

Full documentation: [wayscience.github.io/CytoDxRx](https://wayscience.github.io/CytoDxRx/)

- [Examples](docs/examples.md) — [96-well walkthrough](docs/examples/simulated_96_well.ipynb), [384-well walkthrough](docs/examples/simulated_384_well.ipynb), [CPJUMP1 public pilot](docs/examples/cpjump1_a549.ipynb), [PCCMA neuroblastoma](docs/examples/pccma_neuroblastoma.ipynb), and [cardiac validation plates](docs/examples/validation_plates.ipynb)
- [Inputs & experiment file](docs/inputs.md) — file formats, platemap roles, and `biology_columns`
- [Command line reference](docs/cli.md) — subcommands, `--include`/`--exclude`, and provenance files
- [Corrections](docs/corrections.md) & [Statistics](docs/statistics.md) — methods, formulas, and worked examples
- [Correction plan](docs/plan-file.md) & [Report](docs/report.md) — reviewing, approving, and auditing runs

## Development

CytoDxRx is developed by the Way Lab with Google Antigravity (Gemini Neon) and Claude as AI coding partners.
All statistical tests and correction decisions in the package itself are rule-based and deterministic, with no language model in the runtime decision path.

## Contributing and license

See [CONTRIBUTING.md](https://github.com/WayScience/CytoDxRx/blob/main/CONTRIBUTING.md).
BSD 3-Clause; see [LICENSE](https://github.com/WayScience/CytoDxRx/blob/main/LICENSE).
