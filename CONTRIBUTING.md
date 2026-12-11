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

# rerun the example notebook after changing the package (the docs show its outputs)
uv run --group docs jupyter execute --inplace docs/examples/simulated_experiment.ipynb

# redraw the README animation after changing the package (it shows a real run)
uv run python docs/make_overview_gif.py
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
