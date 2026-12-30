<picture>
  <source media="(prefers-color-scheme: dark)" srcset="logo/with-text-for-dark-bg.svg">
  <img alt="CytoDxRx" height="120" src="logo/with-text-for-light-bg.svg">
</picture>

Diagnose and correct technical artifacts in image-based profiles.

![CytoDxRx inspects the plate design, discovers artifacts, has a person review each correction, and applies the approved ones](docs/_static/overview.gif)

A well's profile reflects where it sat on the plate and how many cells grew in it, not only what was in it.
CytoDxRx finds these position and cell-count effects and corrects only those the plate design can separate from biology.
It reports the rest.

Corrections are fitted on well-level profiles and applied to **well-level or single-cell profiles**.
Each correction is one shift per well and feature, so every cell of a well gets the same shift, and the median of the corrected cells equals the corrected well profile.

## Install

```bash
git clone https://github.com/WayScience/CytoDxRx
cd CytoDxRx
uv sync
```

## Use

Four steps, with a person in the loop:

1. **inspect**: what can the plate design separate from biology?
1. **discover**: test for each artifact on the well-level profiles, fit corrections, write a plan and a report.
1. **review**: a person approves or rejects each correction in the plan.
1. **apply**: add the approved corrections to well-level profiles, single-cell profiles, or both.

## Toy example

CytoDxRx can simulate a small screen: eight 96-well plates in four plate layouts (two replicate plates each), with a row-plus-column tilt planted in every plate.
Each layout places its own 64 compounds at random positions, with DMSO in columns 2 and 11 and the outer columns empty.
The platemap of plate `P00` looks like this (`c` compound, `d` DMSO, `.` empty):

```text
    1  2  3  4  5  6  7  8  9 10 11 12
A   .  d  c  c  c  c  c  c  c  c  d  .
B   .  d  c  c  c  c  c  c  c  c  d  .
C   .  d  c  c  c  c  c  c  c  c  d  .
D   .  d  c  c  c  c  c  c  c  c  d  .
E   .  d  c  c  c  c  c  c  c  c  d  .
F   .  d  c  c  c  c  c  c  c  c  d  .
G   .  d  c  c  c  c  c  c  c  c  d  .
H   .  d  c  c  c  c  c  c  c  c  d  .
```

As files, the simulated screen is a barcode table that gives each plate its platemap, one CSV per platemap, and the well-level profiles:

```text
demo/barcode_platemap.csv      plate,map
                               P00,layout_0
                               P01,layout_0
                               ...

demo/platemaps/layout_0.csv    well,compound,solvent
                               A03,C00-0016,DMSO      <- a compound well
                               ...
                               H02,,DMSO              <- a DMSO (control) well

demo/profiles.parquet          Metadata_Plate  Metadata_Well  Metadata_Cell_Count  f00    f01   ...
                               P00             A02            574                  -1.20  7.11  ...
```

The four steps, in the order they run:

```python
# 1. Write the simulated screen to the folder "demo", with a tilt of moderate size.
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment

experiment_path = write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5))

# Read the experiment file (demo/experiment.yaml), which says where the barcode
# table, the platemaps and the profiles are, and which platemap columns hold the
# well, the compound and the solvent.
from cytodxrx.experiment_file import read_experiment_file

experiment = read_experiment_file(experiment_path)

# 2. Inspect: from the platemaps alone, grade every position effect as correctable
# by design, under an assumption, or not at all (where biology is confounded with
# position), and report anything that weakens those grades.
from cytodxrx.inspect_design import describe_inspection, inspect_experiment

print(describe_inspection(inspect_experiment(experiment)))

# 3. Discover: test the profiles for each artifact, fit a correction for each one,
# and write the plan, the correction tables and the report into a new folder of
# this run, demo/out/<run_id>/; running discover again makes another. A correction is proposed only when its test finds the
# artifact and the design can separate it from biology. Here the tilt is proposed,
# and so is a control-column offset, which the tilt's column part creates.
from cytodxrx.discover import discover_corrections

result = discover_corrections(experiment, "demo/out")

# Review: a person reads the run's report.html and, in its correction_plan.yaml
# (result.plan_path), changes "status: proposed" to "status: approved"
# (or "rejected") for each correction. Nothing is applied without this step.

# 4. Apply: add the approved corrections to the profiles. The corrected profiles
# keep their columns and original units, and the provenance lists what was applied.
from cytodxrx.plan.apply import apply_correction_plan

# 4a. Well-level profiles, the ones discover was fitted on.
corrected_wells, provenance = apply_correction_plan(result.plan_path, result.profiles)

# 4b. Single-cell profiles: the same plan, keyed on Metadata_Plate and
# Metadata_Well. The simulation has no single cells, so here every well stands in
# for three cells; each cell gets its well's shift.
cells = result.profiles.loc[result.profiles.index.repeat(3)]
corrected_cells, provenance = apply_correction_plan(result.plan_path, cells)
```

The imports are placed at the step that uses them, to show what each step needs; in a script, put them at the top.

From the command line:

```bash
uv run cytodxrx inspect demo/experiment.yaml
# discover writes into a new folder of its run, demo/out/<run_id>/, and prints
# the plan's path; run folders sort by time, so the last plan is the newest run
uv run cytodxrx discover demo/experiment.yaml --output-dir demo/out
plan=$(ls demo/out/*/correction_plan.yaml | tail -n 1)
uv run cytodxrx apply "$plan" demo/profiles.parquet --output demo/corrected.parquet

# single cells: the same command; a parquet file is read and written in batches,
# so a file larger than memory works
uv run cytodxrx apply "$plan" cells.parquet --output cells_corrected.parquet
```

The [example notebook](docs/examples/simulated_experiment.ipynb) walks through each step.
Your own data needs a short [experiment file](docs/inputs.md) that points to the profiles and platemaps.
[The statistics page](docs/statistics.md) states every adjustment as a formula, with worked examples that the tests run.

CytoDxRx starts after image analysis, cell quality control and aggregation, and returns profiles in their original units.
Normalize and select features afterwards, for example with [pycytominer](https://github.com/cytomining/pycytominer).

## Documentation

[wayscience.github.io/CytoDxRx](https://wayscience.github.io/CytoDxRx/)

## Contributing and license

See [CONTRIBUTING.md](https://github.com/WayScience/CytoDxRx/blob/main/CONTRIBUTING.md).
BSD 3-Clause; see [LICENSE](https://github.com/WayScience/CytoDxRx/blob/main/LICENSE).
