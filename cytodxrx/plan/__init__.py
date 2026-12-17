"""The correction plan: the file a person reviews, and applying it.

- `cytodxrx.plan.correction_plan`: the plan's entries, its rules, and reading and
  writing ``correction_plan.yaml``.
- `cytodxrx.plan.apply`: adding the approved corrections to well-level or
  single-cell profiles, in memory or one parquet batch at a time.
"""
