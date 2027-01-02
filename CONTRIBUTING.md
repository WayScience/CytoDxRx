# Contributing

Thank you for your interest in CytoDxRx.

## Set up

CytoDxRx uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pre-commit install
```

## Check your work

```bash
# tests
uv run pytest

# linting, formatting and the other checks CI runs
uv run pre-commit run --all-files

# the documentation, with warnings as errors
uv run --group docs sphinx-build -W -b html docs docs/_build/html

# rerun the example notebooks after changing the package (the docs show their outputs)
uv run --group docs jupyter execute --inplace docs/examples/simulated_96_well.ipynb docs/examples/simulated_384_well.ipynb docs/examples/cpjump1_a549.ipynb docs/examples/pccma_neuroblastoma.ipynb
# (validation_plates.ipynb also needs CYTODXRX_CARDIAC_DIR and CYTODXRX_CARDIAC_VALIDATION_PROFILES)

# redraw the README animation after changing the package (it shows a real run)
uv run python docs/make_overview_gif.py

# regenerate benchmark / calibration / design-study tables and figures if those change
uv run python docs/make_benchmark.py
uv run python docs/make_calibration.py
uv run python docs/make_design_study.py
```

### Tests on real screens

Two kinds of tests need data that is too large for the repository and are skipped
without it:

- `-m equivalence`: CytoDxRx reproduces the corrections of the pccma and cardiac
  fibrosis pipelines from their saved data.
- `-m large_data`: CytoDxRx on real screens, checking what it corrects and what
  it leaves alone: the cardiac fibrosis screen (44 plates) and validation plates
  (5 plates), and the public CPJUMP1 pilot (2 plates) plus CPJUMP1 A549 recovery
  plates (4 plates), downloaded once into `~/.cache/cytodxrx` (or `CYTODXRX_DATA_DIR`).
  `tests/large_data.py` says where each dataset comes from.
- `-m benchmark`: runs the full benchmark sweep (slow; set `CYTODXRX_BENCHMARK=1`).

```bash
export CYTODXRX_LARGE_DATA=1   # allow downloading the public datasets
export CYTODXRX_CARDIAC_DIR=/path/to/cardiac_fibrosis_rescue_screen_profiling
export CYTODXRX_CARDIAC_VALIDATION_PROFILES=/path/to/bulk_feature_selected.parquet
export CYTODXRX_PCCMA_DIR=/path/to/pccma_repo1_screen_image_profiling
uv run pytest -m "large_data or equivalence"
```

## Conventions

- Keep pull requests small and focused; one pull request does one thing.
- Every change has tests, and documentation if it changes behavior.
- Tests prefer real over mocked data.
- Expected values in tests come from a person or from an independent calculation, never from the output of the code under test.
  Cases that a scientist can read live in data files: tables in `tests/cases` and drawings of real plates in `tests/approved`.
  A person reviews every change to `tests/data`, `tests/cases` and `tests/approved`.
- Mutation testing (`uv run mutmut run`) injects small faults into the code and checks that a test fails.
  A fault that survives means a missing test.
- Make all technical documentation brief, simple, and true.
- Production code has accurate type hints and numpy-style docstrings that describe every parameter and return value.
  The API reference (`docs/python-api.md`) is generated from the docstrings; add a new module there.
- Tables follow [pycytominer](https://github.com/cytomining/pycytominer) conventions: metadata columns start with `Metadata_`, and features keep their CellProfiler names.
- The numerical decisions are rule-based and recorded.
  Nothing in the package depends on a language model.

## Pull requests

The pull request template has a checklist that includes tests and docs.
Run `uv run pre-commit run --all-files` before opening a pull request.

## Code of conduct

Be kind: see our [code of conduct](https://github.com/WayScience/CytoDxRx/blob/main/CODE_OF_CONDUCT.md).
