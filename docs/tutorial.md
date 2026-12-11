# Tutorial

This walks through the four steps on a simulated experiment that ships with CytoDxRx, so every command runs as it is.
The experiment has four plate layouts of two 96-well plates each, DMSO in columns 2 and 11, compounds between them, and a planted tilt and cell-count effect.

## 1. Write the experiment

```python
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment

write_simulated_experiment("demo", PlantedArtifacts(tilt=0.5, cell_count=1.0))
```

This writes `demo/experiment.yaml`, the barcode table, the platemaps and `demo/profiles.parquet`.
For your own data, write the [experiment file](inputs.md) by hand.

## 2. Inspect the design

```bash
cytodxrx inspect demo/experiment.yaml
```

`inspect` reads only the platemaps.
It grades each position effect (by design, under an assumption, or not identifiable) and reports what can break the assumptions, such as control wells that differ in a platemap column or compounds placed in the order of their identifiers.

## 3. Discover

```bash
cytodxrx discover demo/experiment.yaml --output-dir demo/out
```

`discover` tests for each artifact, fits the corrections, and writes `correction_plan.yaml`, the correction tables, and `report.html`.
Here it proposes `cell_count` and `tilt`; it may also find a control-column offset, because the column part of a tilt makes the two control columns differ.

## 4. Review

Read `demo/out/report.html`.
For each entry, change `status: proposed` to `approved` or `rejected` in `correction_plan.yaml`.
The rules are in [the correction plan file](plan-file.md); in particular, a correction can be approved only together with the corrections it was fitted after.

## 5. Apply

```bash
cytodxrx apply demo/out/correction_plan.yaml demo/profiles.parquet --output demo/corrected.parquet
```

`apply` adds the approved corrections and writes `demo/corrected.parquet.provenance.json` with the plan's checksum and the tables it applied.
The corrected profiles are in their original units; normalize and select features afterwards in your own pipeline.

The same steps are available from Python as `cytodxrx.inspect_design.inspect_experiment`, `cytodxrx.discover.discover_corrections` and `cytodxrx.apply_plan.apply_correction_plan`.
