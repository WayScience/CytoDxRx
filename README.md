# CytoDxRx

Diagnose and correct technical artifacts in image-based profiles.

A well's profile reflects where it sat on the plate and how many cells grew in it, not only what was in it.
CytoDxRx finds these position and cell-count effects and corrects only those the plate design can separate from biology.
It reports the rest.

## Install

```bash
git clone https://github.com/WayScience/CytoDxRx
cd CytoDxRx
uv sync
```

## Use

Four steps, with a person in the loop:

1. **inspect**: what can the plate design separate from biology?
1. **discover**: test for each artifact, fit corrections, write a plan and a report.
1. **review**: a person approves or rejects each correction in the plan.
1. **apply**: add the approved corrections to well or single-cell profiles.

A toy example on simulated plates with a planted tilt:

```python
from cytodxrx.apply_plan import apply_correction_plan
from cytodxrx.discover import discover_corrections
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment

experiment = read_experiment_file(
    write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5))
)
result = discover_corrections(experiment, "demo/out")

# review: read demo/out/report.html, then set "status: approved" in
# demo/out/correction_plan.yaml for each correction you accept

corrected, provenance = apply_correction_plan(
    "demo/out/correction_plan.yaml", result.profiles
)
```

From the command line:

```bash
cytodxrx inspect demo/experiment.yaml
cytodxrx discover demo/experiment.yaml --output-dir demo/out
cytodxrx apply demo/out/correction_plan.yaml demo/profiles.parquet --output demo/corrected.parquet
```

The [example notebook](docs/examples/simulated_experiment.ipynb) walks through each step.
Your own data needs a short [experiment file](docs/inputs.md) that points to the profiles and platemaps.

CytoDxRx starts after image analysis, cell quality control and aggregation, and returns profiles in their original units.
Normalize and select features afterwards, for example with [pycytominer](https://github.com/cytomining/pycytominer).

## Documentation

[wayscience.github.io/CytoDxRx](https://wayscience.github.io/CytoDxRx/)

## Contributing and license

See [CONTRIBUTING.md](https://github.com/WayScience/CytoDxRx/blob/main/CONTRIBUTING.md).
BSD 3-Clause; see [LICENSE](https://github.com/WayScience/CytoDxRx/blob/main/LICENSE).
