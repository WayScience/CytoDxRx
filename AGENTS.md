# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

CytoDxRx diagnoses and corrects technical artifacts (position effects, cell-density or
confluence effects) in plate-based image-based profiles. It takes per-plate well-level
profiles and platemaps, decides which technical artifacts are present and separable from biology,
fits corrections, writes a correction plan for a person to approve, and applies the approved
corrections. It is intended for the cytomining community and follows pycytominer
conventions.

## Commands

```bash
uv sync                                              # environment (dev group)
uv run pytest                                        # tests
uv run pre-commit run --all-files                    # lint, format, spelling, markdown, yaml
uv run --group docs sphinx-build -W -b html docs docs/_build/html   # docs, warnings are errors
```

## Layout

- `cytodxrx/`: the package (flat layout). One module per concept, with numpy-style docstrings.
  - `cytodxrx/corrections/`: one module per technical artifact; each holds only its
    `Correction` class (detect and fit) and helpers specific to it.
  - `cytodxrx/plan/`: the correction plan file (`correction_plan`) and applying it
    (`apply`).
  - Shared numerics live in utility modules, not in a correction: `group_statistics`
    (centering and clipping within groups), `position_map` (row-plus-column maps,
    amplitudes, shrinkage), `permutation_tests`, `plate_scaling`, `config_checks`.
  - Within a module, constants come first, then helpers, then the public functions
    and classes that use them.
- `tests/`: `tests/test_<module>.py` covers `cytodxrx/<module>.py`; shared fixtures and
  design builders are in `tests/conftest.py`. Parameterize cases of one behavior.
- `docs/`: Sphinx (furo theme, myst-nb), published to GitHub Pages on pushes to `main`.
  `docs/python-api.md` builds the API reference from the docstrings; add a new module
  there. `docs/examples/` holds notebooks committed after they are run;
  `docs/statistics.md` states the adjustments as formulas, with examples the tests
  run; `docs/_static/` holds static media such as the README animation.

## Conventions

- Tables follow pycytominer: metadata columns start with `Metadata_` (`Metadata_Plate`,
  `Metadata_Well`), features keep their CellProfiler names; profile files are
  parquet or CSV (`.parquet`, `.csv`, `.csv.gz`), platemaps are CSV, and
  correction tables are parquet.
- Functions take and return DataFrames or arrays. A correction is a class in
  `cytodxrx/corrections/` with `detect` (a permutation test) and `fit` (a shift per
  well and feature), registered in `correction_registry.py`; its shift becomes a
  table keyed on plate and well (`correction_table.py`).
- A correction must be expressible as a constant shift per well and feature in
  original units, so it applies identically to a well's median and to every cell
  in it. (Plate scaling is internal to fitting, not stored in correction tables.)
- Correct a technical artifact only if the design gives a way to estimate it that
  cannot also be the biology of interest (`position_effect_identifiability.py`).
  What counts as biology depends on the hypothesis: the compound always, other
  platemap columns when the experiment file names them. Report what cannot be
  separated and which assumption an estimate relies on, instead of guessing.
- Numerical decisions are rule-based, calibrated and recorded. Do not put a language
  model in the decision path.
- No new dependency without discussion.
- No data in the repository beyond small test fixtures. Never commit large files.

## Working rules

- Keep changes small and focused; one pull request does one thing.
- Make all technical documentation brief, simple, and true.
- Every change has tests, and documentation if it changes behavior.
- Tests prefer real over mocked data.
- Ask before changing the scope, the input contract or a public interface.
- All production code must include accurate type hints and docstrings with complete descriptions of parameters and return values.

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks, and the glossary in `docs/glossary.md` for the terms used here.
