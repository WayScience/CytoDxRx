# CytoDxRx

Diagnose and correct technical artifacts in image-based profiles.

## Why

In plate-based image-based profiling, a well's profile reflects where the well sits on the plate and how many cells grew in it, as well as what is in it.
Row and column gradients, differences between control columns, alternating-row patterns and cell-density effects are examples.
Left uncorrected, these effects can be mistaken for biology.
They can also inflate replicate agreement when replicates share a well position.
Which technical artifacts are present in an experiment, and which can be separated from biology at all, depends on the plate design.

## What correction gives you

Profiles whose differences reflect what was applied to the wells rather than where the wells were.
A report that says what was found, what was corrected and what could not be separated from biology.

## What it does

CytoDxRx follows a human-in-the-loop workflow:

1. **inspect**: read the platemaps and report which technical artifacts the design can separate from biology, and under which assumptions.
1. **discover**: test for each technical artifact on the well-level profiles, fit corrections for the ones found, and write a correction plan file and a report.
1. **review**: a person reads the report and approves the correction plan.
1. **apply**: apply the approved corrections to well-level or single-cell profiles.

Detection and fitting use well-level profiles.
Corrections are constants per well and feature, so the same numbers apply to every cell in a well.

It corrects a technical artifact only if the plate design gives a way to estimate it that cannot also be the biology of interest.
Where biology sits at the same positions as a technical factor, for example a cell type in its own columns, CytoDxRx reports the artifact and does not correct it.
The compound is always biology; other biology, such as a cell type, is named in the experiment file.

It can correct four technical artifacts: an offset between control columns, an offset between the control columns and the interior of the plate, the effect of the number of cells in a well, and a row-plus-column tilt with one amplitude per plate layout.
From the same data it reproduces the corrections of the pccma neuroblastoma pipeline and the tilt of the cardiac fibrosis screen.

```bash
cytodxrx inspect experiment.yaml
cytodxrx discover experiment.yaml --output-dir out
# read out/report.html, approve entries in out/correction_plan.yaml
cytodxrx apply out/correction_plan.yaml profiles.parquet --output corrected.parquet
```

See the tutorial in the docs for a run on a simulated experiment.

## What it expects

Per-plate well-level profiles (un-normalized, after cell quality control), the platemaps, a small experiment file that says where they are, and optionally a cell count per well and labels for validation.

## What it is not

CytoDxRx starts after image analysis, cell quality control and aggregation.
It does not segment cells, extract features, aggregate cells to wells or select features.
Use tools such as [CytoTable](https://github.com/cytomining/CytoTable), [coSMicQC](https://github.com/cytomining/coSMicQC) and [pycytominer](https://github.com/cytomining/pycytominer) for those.

## Install

CytoDxRx is not yet released.
To work on it from a source checkout:

```bash
git clone https://github.com/WayScience/CytoDxRx
cd CytoDxRx
uv sync
```

## Contributing

Please see [CONTRIBUTING.md](https://github.com/WayScience/CytoDxRx/blob/main/CONTRIBUTING.md).

## License

BSD 3-Clause.
See [LICENSE](https://github.com/WayScience/CytoDxRx/blob/main/LICENSE).
