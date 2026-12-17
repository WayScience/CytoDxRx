# The correction plan file

`cytodxrx discover` writes a correction plan file, `correction_plan.yaml`, next to the correction tables (`corrections/`), the inspection (`inspection.json`) and the report (`report.html`).
A person reads the report, changes the `status` of entries, and `cytodxrx apply` uses only the approved entries.

```yaml
cytodxrx_plan: 2
software_version: 0.1.0
run_id: 20261217T153045Z-1a2b3c4d     # the discover run; the report shows it too
experiment_file: ../experiment.yaml   # relative to the plan
experiment:
  plate_format: [16, 24]
  plates: [BR00149332, BR00149333]
  wells: 768
  features: 2996
decision_rules:
  significance_level: 0.01
  n_permutations: 199
  cell_count_adjustment: none         # from the experiment file
  skipped: {}                         # artifacts not tested, and why
entries:
  - technical_artifact: tilt
    status: proposed                  # proposed, approved or rejected
    found: true
    identifiability: under_assumption # by_design, under_assumption or not_identifiable
    assumptions: [compounds are placed independently of position]
    applied_before: [control_column_offset, control_interior_offset, cell_count]
    evidence:
      statistic: 0.27
      null_mean: 0.0001
      p_value: 0.005
      n_permutations: 199
      description: correlation between each held-out plate layout's compound profiles and ...
      tested: true
    correction_table:
      path: corrections/20261217T153045Z-1a2b3c4d/tilt.parquet
      sha256: 5f1c...                 # apply stops if the file changed
      corrected_features: 2587
    notes: [tilt fitted on 8579 compound wells in 9 plate layouts]
```

There is one entry per tested artifact, in the correction order.

## One run, one plan

Each `discover` run has a `run_id`: the time it started and a random part.
The plan records it, the report shows it at the top, and the run's tables are in `corrections/<run_id>/`.
Approve a plan only from the report with the same `run_id`.

A run writes its tables to its own folder and stages the report, the inspection and the plan.
Only when all are written does it move them into place, the plan last, and delete the tables of earlier runs.
A run that stops early leaves the previous plan, its tables and its report as they were.
A run holds a lock on the folder (`.cytodxrx-discover.lock`) from start to end, so a second run into the same folder stops at once instead of deleting the first run's tables.
Files that are replaced keep their permissions.

## Rules

- `discover` proposes an entry when its test finds the artifact and the design can separate it from biology; otherwise it writes the entry as `rejected`.
  `--include` proposes an identifiable artifact even if its test does not find it, and `--exclude` leaves an artifact out.
- A person changes an entry to `approved` or `rejected`.
  Nothing else in the file is meant to be edited by hand.
- `apply` applies only `approved` entries, in the package's fixed order.
- An entry that is `not_identifiable`, or that could not be fitted, cannot be approved.
- Each entry was fitted after the corrections in its `applied_before`.
  It can be approved only if those are exactly the approved entries before it; otherwise its table does not fit the approved corrections, and `apply` stops and asks for `discover` to be run again with that choice.
- Unknown keys are an error, so a typo cannot silently change what is applied.
- The correction plan records the version of CytoDxRx that wrote it, and `apply` writes a provenance file next to its output with the plan's checksum, its `run_id` and the tables it applied.
  `apply` reads the plan and each table once, so what it applies and the checksums it records are of the same bytes.
- `cytodxrx apply` stages the output and its provenance, removes the old provenance file, then moves the output and the provenance into place.
  While one `apply` at a time writes to an output, its provenance file always describes it; an interrupted `apply` can leave an output without one, never with another run's.
  Two `apply` runs writing the same output at once are not supported.

## Versions

`cytodxrx_plan` is the version of this format.
A change that an older CytoDxRx could not read raises it by one, and `read_correction_plan` keeps reading the older versions it lists in `SUPPORTED_VERSIONS`.
Version 2 added `run_id`; a version 1 plan has none and is still read and applied.
