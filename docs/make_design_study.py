"""Measure false positives and power by plate design on calibrated screens.

For each calibrated screen of ``docs/_static/calibration_parameters.csv`` that
the simulator reproduces (CPJUMP1, CHP-134 and the cardiac screen; see
``docs/calibration.md``), and each plate design of `DESIGNS`:

- **null**: screens with no artifact, to count how often each test fires
  (1,000 screens for the base design, 200 for the others);
- **power**: screens with one artifact of one size, to count how often its own
  test finds it (60 screens each).

Run (``--summarize`` redoes only the summaries of the last run):

    uv run python docs/make_design_study.py

It writes ``docs/_static/design_study.parquet`` (one row per screen and test) and
``docs/_static/design_null.csv``, ``docs/_static/design_power.csv`` and
``docs/_static/design_table.csv`` (for ``docs/design.md``).
"""

import io
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from cytodxrx.atomic_files import write_atomically
from cytodxrx.calibration import SimulationParameters
from cytodxrx.design_study import StudyDesign, run_cell
from cytodxrx.simulation import PlantedArtifacts

STATIC = Path(__file__).parent / "_static"
RESULTS = STATIC / "design_study.parquet"
SCREENS = ("CPJUMP1 A549", "pccma CHP-134", "cardiac screen")
DESIGNS = (
    StudyDesign("base"),
    *(StudyDesign(f"{n} interior DMSO", interior_controls=n) for n in (0, 4, 8, 32)),
    StudyDesign("16 interior DMSO in one column", interior_placement="column"),
    StudyDesign("16 interior DMSO in edge rows", interior_placement="edge_rows"),
    StudyDesign("no control columns", control_columns=()),
    StudyDesign("four control columns", control_columns=(1, 2, 23, 24)),
    StudyDesign("3 plates per layout", plates_per_layout=3),
    StudyDesign("4 plates per layout", plates_per_layout=4),
)
SIZES = {
    "control_column_offset": (0.5, 1.0, 2.0),
    "control_interior_offset": (0.25, 0.5, 1.0),
    "tilt": (0.1, 0.2, 0.4),
    "cell_count": (0.5, 1.0, 2.0),
}
NULL_SCREENS = {"base": 1000}
NULL_DEFAULT = 200
POWER_SCREENS = 60
CHUNK = 20


def _screens() -> dict[str, SimulationParameters]:
    table = pd.read_csv(STATIC / "calibration.csv")
    calibrated = table[table["fit"] == "first half, calibrated"].set_index("screen")
    return {
        name: SimulationParameters.from_row(calibrated.loc[name].to_dict())
        for name in SCREENS
    }


def _jobs() -> list[tuple]:
    jobs = []
    for screen, design in itertools.product(SCREENS, DESIGNS):
        n_null = NULL_SCREENS.get(design.name, NULL_DEFAULT)
        cells = [("none", 0.0, n_null)] + [
            (artifact, size, POWER_SCREENS)
            for artifact, sizes in SIZES.items()
            for size in sizes
        ]
        for artifact, size, n in cells:
            for start in range(0, n, CHUNK):
                jobs.append(
                    (screen, design, artifact, size, range(start, start + CHUNK))
                )
    return jobs


def _run(job: tuple) -> pd.DataFrame:
    screen, design, artifact, size, seeds = job
    planted = PlantedArtifacts(**({} if artifact == "none" else {artifact: size}))
    cell = run_cell(_screens()[screen], design, planted, seeds)
    return cell.assign(screen=screen, design=design.name, planted=artifact, size=size)


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count how often each test fired without artifacts, and found its own.

    The power is also given on the even and the odd seeds apart, so that a
    design minimum chosen on one half can be checked on the other.
    """
    null = results[results["planted"] == "none"]
    null = (
        null.groupby(["screen", "design", "technical_artifact"])
        .agg(
            screens=("found", "size"),
            tested=("tested", "mean"),
            fired=("found", "mean"),
        )
        .reset_index()
    )
    own = results[results["planted"] == results["technical_artifact"]]
    own = own.assign(even=own["seed"] % 2 == 0)
    keys = ["screen", "design", "planted", "size"]
    power = own.groupby(keys).agg(
        screens=("found", "size"), tested=("tested", "mean"), power=("found", "mean")
    )
    halves = own.groupby([*keys, "even"])["found"].mean().unstack("even")
    power["power_even_seeds"] = halves[True]
    power["power_odd_seeds"] = halves[False]
    return null, power.reset_index()


DOCS_POWER = {
    "control_column_offset": 0.5,
    "control_interior_offset": 0.5,
    "cell_count": 1.0,
    "tilt": 0.1,
}
"""The size at which the docs table compares each artifact's power."""
DOCS_NAMES = {
    "control_column_offset": "control column",
    "control_interior_offset": "control interior",
    "cell_count": "cell count",
    "tilt": "tilt",
}


def design_table(results: pd.DataFrame, power: pd.DataFrame) -> pd.DataFrame:
    """One row per design: the highest false-positive rate, and each power.

    The false-positive rate is the share of screens without artifacts in which
    any test fired, the highest over the screens; each power is the mean over
    the screens at the size of `DOCS_POWER`, or ``untested``.
    """
    null = results[results["planted"] == "none"]
    fired = (
        null.groupby(["design", "screen", "seed"])["found"]
        .any()
        .groupby(["design", "screen"])
        .mean()
        .groupby("design")
        .max()
    )
    table = pd.DataFrame({"any test fired": fired.round(3)})
    for artifact, size in DOCS_POWER.items():
        cell = power[(power["planted"] == artifact) & (power["size"] == size)]
        mean = cell.groupby("design")[["power", "tested"]].mean()
        label = f"{DOCS_NAMES[artifact]} {size:g}"
        table[label] = [
            "untested" if mean.loc[d, "tested"] == 0 else f"{mean.loc[d, 'power']:.2f}"
            for d in table.index
        ]
    order = [design.name for design in DESIGNS]
    return table.loc[order].rename_axis("design").reset_index()


def main() -> None:
    """Run the study, or with ``--summarize`` only summarize its last run."""
    if "--summarize" in sys.argv:
        results = pd.read_parquet(RESULTS)
    else:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            results = pd.concat(pool.map(_run, _jobs(), chunksize=1), ignore_index=True)
        buffer = io.BytesIO()
        results.to_parquet(buffer, index=False, compression="zstd")
        write_atomically(RESULTS, buffer.getvalue())
    null, power = summarize(results)
    write_atomically(STATIC / "design_null.csv", null.round(4).to_csv(index=False))
    write_atomically(STATIC / "design_power.csv", power.round(3).to_csv(index=False))
    write_atomically(
        STATIC / "design_table.csv", design_table(results, power).to_csv(index=False)
    )


if __name__ == "__main__":
    main()
