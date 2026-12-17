"""Run the benchmark sweep and draw the figure of docs/benchmark.md.

The sweep (`cytodxrx.benchmark.run_sweep`) simulates 1,000 screens and takes about
five minutes. It writes the mean scores to docs/_static/benchmark.csv and draws
docs/_static/benchmark.png and the table docs/_static/benchmark_table.csv from
them, so rerun it after a change to the package:

    uv run python docs/make_benchmark.py

With ``--plot-only`` it redraws the figure and table from the saved scores.
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from cytodxrx.benchmark import HIT_MODELS, run_sweep, summarize

STATIC = Path(__file__).parent / "_static"
SCORES = STATIC / "benchmark.csv"
FIGURE = STATIC / "benchmark.png"
TABLE = STATIC / "benchmark_table.csv"
TABLE_HITS, TABLE_HIT_RATE = "shared direction", 0.5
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


def draw(summary: pd.DataFrame) -> None:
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
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURE, dpi=110)


def table(summary: pd.DataFrame) -> None:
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
    out = left.join(found).reset_index()
    out.round(2).to_csv(TABLE, index=False, na_rep="")


def main() -> None:
    """Run the sweep (unless ``--plot-only``), save the scores and draw the figure."""
    if "--plot-only" not in sys.argv:
        summarize(run_sweep()).round(3).to_csv(SCORES, index=False)
    summary = pd.read_csv(SCORES)
    draw(summary)
    table(summary)


if __name__ == "__main__":
    main()
