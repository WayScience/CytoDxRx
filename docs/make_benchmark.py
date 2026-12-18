"""Run the benchmark sweep and draw the figure of docs/benchmark.md.

The sweep (`cytodxrx.benchmark.run_sweep`) simulates 1,000 screens and takes about
five minutes. It writes the mean scores to docs/_static/benchmark.csv and draws
docs/_static/benchmark.png and the table docs/_static/benchmark_table.csv from
them, so rerun it after a change to the package:

    uv run python docs/make_benchmark.py

With ``--plot-only`` it redraws the figure and table from the saved scores.

All three files carry the identifier of the sweep they come from (a hash of its
settings and the time it finished): a ``sweep`` column in the two tables, and the
caption and ``Description`` metadata of the figure. They are written to
temporary files and moved into place only once all three are done, so the
figure and table on the page always come from one completed sweep
(``tests/test_benchmark.py`` checks that they match).
"""

import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from cytodxrx.benchmark import (
    ARTIFACT_SETTINGS,
    HIT_MODELS,
    HIT_RATES,
    run_sweep,
    summarize,
)

STATIC = Path(__file__).parent / "_static"
SCORES = STATIC / "benchmark.csv"
FIGURE = STATIC / "benchmark.png"
TABLE = STATIC / "benchmark_table.csv"
TABLE_HITS, TABLE_HIT_RATE = "shared direction", 0.5
SEEDS = range(10)
PANELS = ["none", "tilt 1", "control column 2", "control interior 2", "all"]
METHODS = {
    "no_correction": ("no correction", "#8a8a8a", "-"),
    "cytodxrx": ("CytoDxRx", "#257de0", "-"),
    "cytodxrx_observed_count": ("CytoDxRx, observed count", "#00b894", "--"),
    "b_score": ("B-score", "#f47230", "-"),
}
ROWS = [
    ("auc", "hit-calling AUC", (0.5, 1.02)),
    ("specificity", "specificity at RMS > 1", (0.0, 1.02)),
]


def sweep_identifier() -> str:
    """Name a sweep by a hash of its settings and the time it finished."""
    settings = {
        "hit_rates": HIT_RATES,
        "hit_models": HIT_MODELS,
        "artifacts": {name: asdict(p) for name, p in ARTIFACT_SETTINGS.items()},
        "seeds": list(SEEDS),
    }
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    finished = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{digest.hexdigest()[:12]}-{finished}"


def _temporary(path: Path) -> Path:
    """Return the temporary file that ``path`` is written to first."""
    return path.with_name(f".{path.stem}.tmp{path.suffix}")


def draw(summary: pd.DataFrame, path: Path) -> None:
    """Draw AUC and specificity against hit rate, by hit model and artifact."""
    hit_models = list(HIT_MODELS)
    n_rows = len(ROWS) * len(hit_models)
    fig, axes = plt.subplots(
        n_rows, len(PANELS), figsize=(13, 2.3 * n_rows), sharex=True, sharey="row"
    )
    for model_index, hits in enumerate(hit_models):
        for row_index, (score, label, limits) in enumerate(ROWS):
            row = model_index * len(ROWS) + row_index
            for column, artifacts in enumerate(PANELS):
                ax = axes[row, column]
                part = summary[
                    (summary["hits"] == hits) & (summary["artifacts"] == artifacts)
                ]
                for method, (name, color, style) in METHODS.items():
                    line = part[part["method"] == method]
                    ax.plot(
                        line["hit_rate"] * 100,
                        line[score],
                        color=color,
                        linestyle=style,
                        linewidth=2,
                        marker="o",
                        markersize=4,
                        label=name,
                    )
                ax.set_ylim(*limits)
                ax.grid(color="#e6e6e6", linewidth=0.8)
                ax.spines[["top", "right"]].set_visible(False)
                if row == 0:
                    ax.set_title(f"planted: {artifacts}", fontsize=10)
                if column == 0:
                    ax.set_ylabel(f"{hits} hits\n{label}", fontsize=9)
                if row == n_rows - 1:
                    ax.set_xlabel("hit rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False)
    sweep = summary["sweep"].iloc[0]
    fig.text(0.99, 0.003, f"sweep {sweep}", ha="right", va="bottom", fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    fig.savefig(path, dpi=110, metadata={"Description": f"sweep {sweep}"})
    plt.close(fig)


def table(summary: pd.DataFrame, path: Path) -> None:
    """Write the share of each artifact left and how often CytoDxRx found each."""
    part = summary[
        (summary["hits"] == TABLE_HITS) & (summary["hit_rate"] == TABLE_HIT_RATE)
    ]
    left = part.pivot_table(
        index="artifacts",
        columns="method",
        values="artifact_left",
        sort=False,
        dropna=False,
    )[list(METHODS)].rename(
        columns={m: f"left: {n}" for m, (n, _, _) in METHODS.items()}
    )
    found = part[part["method"] == "cytodxrx"].set_index("artifacts")[
        [c for c in part.columns if c.startswith("found_")]
    ]
    found.columns = [c.replace("found_", "found: ") for c in found.columns]
    out = left.join(found).reset_index().round(2)
    out["sweep"] = summary["sweep"].iloc[0]
    out.to_csv(path, index=False, na_rep="")


def main() -> None:
    """Run the sweep (unless ``--plot-only``), then write scores, figure and table."""
    if "--plot-only" in sys.argv:
        summary = pd.read_csv(SCORES)
    else:
        summary = summarize(run_sweep(seeds=SEEDS)).round(3)
        summary["sweep"] = sweep_identifier()
    summary.to_csv(_temporary(SCORES), index=False)
    draw(summary, _temporary(FIGURE))
    table(summary, _temporary(TABLE))
    for path in (SCORES, FIGURE, TABLE):
        os.replace(_temporary(path), path)


if __name__ == "__main__":
    main()
