<picture>
  <source media="(prefers-color-scheme: dark)" srcset="logo/with-text-for-dark-bg.svg">
  <img alt="CytoDxRx" height="120" src="logo/with-text-for-light-bg.svg">
</picture>

Diagnose and correct technical artifacts in plate-based image-based profiles.

![CytoDxRx inspects the plate design, discovers artifacts, has a person review each correction, and applies the approved ones](docs/_static/overview.gif)

A well's profile reflects where it sat on the plate and how many cells grew in it, not only what was in it.
CytoDxRx tests for these technical artifacts and corrects **only** those your plate design can separate from biology.
Anything confounded with biology is reported, never silently adjusted.

## Where it fits

CytoDxRx runs **after** image analysis, cell quality control, and well aggregation, and **before** normalization and feature selection (for example with [pycytominer](https://github.com/cytomining/pycytominer)):

```text
images -> features & QC -> well profiles -> [ CytoDxRx ] -> normalize & feature select
                                                 |
                                                 +-> also applies to single-cell profiles
```

Corrections are fitted on **un-normalized well-level profiles** as one additive shift per well and feature in original units.
Because every cell in a well receives the same shift, the same approved plan applies to **well-level or single-cell profiles**, and the median of the corrected cells equals the corrected well profile.

## What it checks

CytoDxRx tests and fits four artifacts in a fixed dependency order:

| Artifact                  | What it captures                                            |
| ------------------------- | ----------------------------------------------------------- |
| `control_column_offset`   | Differences between control-only columns on a plate         |
| `control_interior_offset` | Offset between control columns and interior controls        |
| `cell_count`              | Feature drift with well cell count (opt-in mode required)   |
| `tilt`                    | Smooth row-plus-column gradient shared across plate layouts |

Each artifact is graded from the platemaps alone as `by_design`, `under_assumption`, or `not_identifiable`.
Only identifiable artifacts that pass their permutation test are proposed for approval.

## How it works

Four steps, with a person in the loop:

1. **Inspect** — Read only the platemaps to see which artifacts your plate design can separate from biology.
1. **Discover** — Test the well-level profiles, fit corrections, and write a run folder (`<output-dir>/<run_id>/`) with `report.html`, `correction_plan.yaml`, and parquet correction tables.
1. **Review** — Read `report.html` and change `status: proposed` to `status: approved` (or `rejected`) in `correction_plan.yaml` (and set `acknowledged_assumptions: true` for any `under_assumption` entry you approve). Nothing is applied until you approve it.
1. **Apply** — Add the approved shifts to well-level profiles, single-cell profiles, or both, writing a `.provenance.json` record alongside the output.

## Install

Requires Python 3.11–3.14 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/WayScience/CytoDxRx
cd CytoDxRx
uv sync
```

## Quickstart (simulated screen)

Simulate an eight-plate 96-well screen (four plate layouts, two replicate plates each, DMSO controls in columns 2 and 11, compounds in columns 3–10, and a planted row-plus-column tilt):

```bash
uv run python -c '
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment
print(write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5)))
'
```

That writes `demo/experiment.yaml`, `demo/barcode_platemap.csv`, `demo/platemaps/*.csv`, and `demo/profiles.parquet`.
Now run the four steps from the command line:

```bash
# 1. Inspect the plate design (reads platemaps only; writes demo/inspection.json)
uv run cytodxrx inspect demo/experiment.yaml

# 2. Discover artifacts (writes a new run folder demo/out/<run_id>/)
uv run cytodxrx discover demo/experiment.yaml --output-dir demo/out

# 3. Review: open demo/out/<run_id>/report.html, then edit correction_plan.yaml
#    and change "status: proposed" to "status: approved" (or "rejected").
#    For each under_assumption entry you approve, also set
#    "acknowledged_assumptions: true" after reviewing its assumptions.
plan=$(ls demo/out/*/correction_plan.yaml | tail -n 1)

# 4. Apply approved corrections to well-level profiles (writes demo/corrected.parquet
#    and demo/corrected.parquet.provenance.json)
uv run cytodxrx apply "$plan" demo/profiles.parquet --output demo/corrected.parquet

# Single-cell profiles use the exact same command (streamed in batches for large parquet files)
uv run cytodxrx apply "$plan" cells.parquet --output cells_corrected.parquet
```

### From Python

```python
from cytodxrx.discover import discover_corrections
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import describe_inspection, inspect_experiment
from cytodxrx.plan.apply import apply_correction_plan
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment

# Generate a toy screen and load its experiment.yaml
experiment_path = write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5))
experiment = read_experiment_file(experiment_path)

# 1. Inspect the plate design
print(describe_inspection(inspect_experiment(experiment)))

# 2. Discover artifacts (writes report.html, correction_plan.yaml, and tables)
result = discover_corrections(experiment, "demo/out")

# 3. Review result.run_dir / "report.html" and edit result.plan_path
#    to set status: approved (or rejected). For each under_assumption entry
#    you approve, also set acknowledged_assumptions: true after reviewing its
#    assumptions. Calling apply before approving returns unmodified profiles.

# 4. Apply approved corrections to well-level or single-cell profiles
corrected_wells, provenance = apply_correction_plan(result.plan_path, result.profiles)

cells = result.profiles.loc[result.profiles.index.repeat(3)]
corrected_cells, provenance = apply_correction_plan(result.plan_path, cells)
```

## Run on your own screen

Point a short `experiment.yaml` at your barcode table, platemap CSVs, and un-normalized well-level profiles (`.parquet`, `.csv`, or `.csv.gz` with `Metadata_Plate` and `Metadata_Well`):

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
