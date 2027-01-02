"""Draw docs/_static/overview.gif, the 384-well animation at the top of the README.

The animation runs CytoDxRx on a simulated 384-well screen (eight 16 x 24 plates
across four plate layouts, empty outer perimeter rows A/P and columns 1/24,
DMSO in columns 2 and 23 plus 16 randomly scattered interior DMSO wells, and
planted control-column offset, control-to-interior offset, and 2D tilt). Every
number and plate drawn comes from that run, so rerun this script after a change
to the package:

    uv run python docs/make_overview_gif.py
"""

import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from cytodxrx.design import BarcodeColumns, PlatemapColumns, build_experiment_design
from cytodxrx.discover import discover_corrections
from cytodxrx.experiment import Experiment
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import inspect_experiment
from cytodxrx.plan.apply import apply_correction_plan
from cytodxrx.plate import PLATE_384
from cytodxrx.simulation import (
    PlantedArtifacts,
    simulate_profiles,
    simulated_platemaps,
)

STATIC_DIR = Path(__file__).parent / "_static"
OUTPUT = STATIC_DIR / "overview.gif"
SLIDES_DIR = STATIC_DIR / "overview_slides"
ICON_PATH = STATIC_DIR / "cytodxrx_icon.png"
STEPS = ["problem", "inspect", "discover", "review", "apply"]
N_ROWS, N_COLUMNS = 16, 24
PLATE_KEY = ["Metadata_Plate", "Metadata_Well"]

# Colors: diverging map for profile values, warm CytoDxRx brown accent, role palette.
DIVERGING = "RdBu_r"
ACCENT = "#8D5B3B"
ACCENT_SOFT = "#c99f7e"
ACCENT_DARK = "#5e361e"
SLATE = "#505060"
MUTED = "#686878"
DOT_IDLE = "#c9ccd4"
EMPTY_WELL = "#e8eaee"
CODE_BG = "#eef0f5"
CODE_EDGE = "#c2c7d4"
BOX_BG = "#faf3eb"
BOX_EDGE = "#b07c56"
ROLE_COLORS = {"empty": EMPTY_WELL, "control": "#e6b873", "compound": "#505060"}

# Hold durations split across 5 advancer phases (dots light up before transitioning).
HOLD = {"problem": 5200, "inspect": 6800, "discover": 6400, "review": 6000}
PHASE_WEIGHTS = (0.28, 0.22, 0.20, 0.18, 0.12)
ARROW_HEAD_PHASE = 4
CROSSFADE_FRAMES = 6
CROSSFADE_MS = 65
APPLY_TRANSITION_FRAMES = 12
APPLY_TRANSITION_MS = 65
APPLY_HOLD_MS = 6000


def run_384_example(folder: Path) -> dict:
    """Run every step on an 8-plate 384-well screen with empty border A/P & 1/24."""
    barcodes, raw_platemaps = simulated_platemaps(
        plate_format=PLATE_384,
        n_layouts=4,
        plates_per_layout=2,
        interior_controls=16,
        seed=0,
    )
    # Leave outer rows A and P empty (matching outer columns 1 and 24)
    platemaps = {
        name: pm[~pm["well"].str.startswith(("A", "P"))].reset_index(drop=True)
        for name, pm in raw_platemaps.items()
    }
    design = build_experiment_design(
        barcodes,
        platemaps,
        PLATE_384,
        BarcodeColumns("plate", "map"),
        PlatemapColumns("well", "compound", solvent="solvent"),
    )
    experiment_obj = Experiment(plate_format=PLATE_384, design=design)
    sim = simulate_profiles(
        experiment_obj,
        PlantedArtifacts(
            control_column_offset=1.5,
            control_interior_offset=1.0,
            tilt=1.0,
        ),
        n_features=30,
        seed=0,
    )
    (folder / "platemaps").mkdir(parents=True, exist_ok=True)
    barcodes.to_csv(folder / "barcode_platemap.csv", index=False)
    for name, pm in platemaps.items():
        pm.to_csv(folder / "platemaps" / f"{name}.csv", index=False)
    sim.profiles.to_parquet(folder / "profiles.parquet", index=False)

    exp_cfg = {
        "cytodxrx_experiment": 1,
        "plate_format": 384,
        "barcode_file": "barcode_platemap.csv",
        "platemap_dir": "platemaps",
        "barcode_columns": {"plate": "plate", "platemap": "map"},
        "platemap_columns": {
            "well": "well",
            "compound": "compound",
            "solvent": "solvent",
        },
        "profiles": "profiles.parquet",
        "cell_count_column": "Metadata_Cell_Count",
    }
    exp_path = folder / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(exp_cfg, sort_keys=False), encoding="utf-8")

    experiment = read_experiment_file(exp_path)
    inspection = inspect_experiment(experiment)
    result = discover_corrections(experiment, folder / "out")
    plan = result.plan_path
    text = plan.read_text(encoding="utf-8").replace(
        "status: proposed", "status: approved"
    )
    text = text.replace(
        "acknowledged_assumptions: false", "acknowledged_assumptions: true"
    )
    plan.write_text(text, encoding="utf-8")
    corrected, _ = apply_correction_plan(plan, result.profiles)
    platemap = pd.read_csv(folder / "platemaps" / "layout_0.csv")
    return {
        "inspection": inspection,
        "entries": result.plan.entries,
        "features": result.run.features,
        "before": result.profiles,
        "after": corrected,
        "platemap": platemap,
        "replicates": result.replicates,
    }


def well_grid(values: pd.Series) -> np.ndarray:
    """Put values indexed by well name (A01 ... P24) on a 16 x 24 grid."""
    grid = np.full((N_ROWS, N_COLUMNS), np.nan)
    for well, value in values.items():
        grid[ord(well[0]) - ord("A"), int(well[1:]) - 1] = value
    return grid


def position_view(
    values: pd.Series, reference: pd.DataFrame, feature: str, *, center: bool = True
) -> np.ndarray:
    """Values of one feature by well position in uncorrected plate-MAD units."""
    by_plate = reference.groupby("Metadata_Plate")[feature]
    median = by_plate.transform("median")
    spread = by_plate.transform(lambda x: 1.4826 * (x - x.median()).abs().median())
    scored = (values - median) / spread if center else values / spread
    return well_grid(scored.groupby(reference["Metadata_Well"]).median())


def strongest_position_feature(profiles: pd.DataFrame, features: list[str]) -> str:
    """The feature whose position view varies most, to show the tilt clearly."""
    return max(
        features,
        key=lambda f: np.nanstd(position_view(profiles[f], profiles, f)),
    )


def role_grid(platemap: pd.DataFrame) -> np.ndarray:
    """Platemap roles on the grid: 0 empty, 1 control (DMSO only), 2 compound."""
    roles = np.where(platemap["compound"].notna(), 2, 1)
    return np.nan_to_num(well_grid(pd.Series(roles, index=platemap["well"])), nan=0)


def draw_cytomining_footer(fig: plt.Figure) -> None:
    """Draw a compact bottom strip showing where CytoDxRx sits in cytomining."""
    # (label, facecolor, edgecolor, textcolor, weight)
    stages = [
        ("Features", "#f4f5f7", "#cfd3dc", SLATE, "normal"),
        ("CytoTable", "#fdf5dc", "#d4a024", "#7a5400", "bold"),
        ("coSMicQC", "#f8e6f6", "#a32f96", "#6b1762", "bold"),
        ("pycytominer: Aggregate", "#f3e8f6", "#9b6ba6", "#5e3668", "bold"),
        ("CytoDxRx", ACCENT, ACCENT, "white", "bold"),
        ("Normalize & Select", "#f3e8f6", "#9b6ba6", "#5e3668", "bold"),
    ]
    x = 0.04
    y = 0.045
    renderer = fig.canvas.get_renderer()
    for i, (label, fc, ec, tc, wt) in enumerate(stages):
        chip = fig.text(
            x,
            y,
            label,
            fontsize=8.3,
            weight=wt,
            color=tc,
            va="center",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": fc, "edgecolor": ec},
        )
        w = chip.get_window_extent(renderer).width / fig.bbox.width
        x += w + 0.012
        if i < len(stages) - 1:
            arrow = fig.text(x, y, "→", fontsize=9, color=MUTED, va="center")
            x += arrow.get_window_extent(renderer).width / fig.bbox.width + 0.012


def draw_dotted_advancer(
    fig: plt.Figure,
    active_step: str,
    arrow_phase: int = 0,
) -> None:
    """Draw the 5 step chips joined by dotted-arrow advancers in the header.

    ``arrow_phase`` (0..4) progressively illuminates the three dots and
    arrowhead after ``active_step`` so viewers clearly see the upcoming step
    transition.
    """
    renderer = fig.canvas.get_renderer()
    active_idx = STEPS.index(active_step)

    # Measure chip widths first so the strip aligns flush to the right margin.
    chip_x = 0.445
    y_chip = 0.915
    conn_w = 0.029  # space reserved for three dots + arrowhead between chips
    gap_pad = 0.008

    overlay = fig.add_axes((0.0, 0.0, 1.0, 1.0), zorder=5)
    overlay.set_xlim(0.0, 1.0)
    overlay.set_ylim(0.0, 1.0)
    overlay.patch.set_alpha(0.0)
    overlay.axis("off")

    for k, step in enumerate(STEPS):
        is_active = k == active_idx
        is_done = k < active_idx
        fc = ACCENT if is_active else ("#f6ede4" if is_done else "white")
        ec = ACCENT if is_active else (ACCENT_SOFT if is_done else "#cccccc")
        tc = "white" if is_active else (ACCENT_DARK if is_done else MUTED)
        chip = fig.text(
            chip_x,
            y_chip,
            f"{k} {step}",
            fontsize=8.2,
            weight="bold" if is_active else "normal",
            color=tc,
            va="center",
            bbox={"boxstyle": "round,pad=0.23", "facecolor": fc, "edgecolor": ec},
        )
        bbox = chip.get_window_extent(renderer)
        w = bbox.width / fig.bbox.width
        y_mid = (bbox.y0 + bbox.y1) / (2.0 * fig.bbox.height)
        chip_x += w + gap_pad

        if k < len(STEPS) - 1:
            # Draw 3 evenly spaced dots + small right-pointing arrowhead.
            xs = [chip_x + conn_w * frac for frac in (0.12, 0.36, 0.60)]
            for dot_i, dx in enumerate(xs):
                if k < active_idx:
                    color = ACCENT_SOFT
                    size = 13.0
                elif k == active_idx and arrow_phase > dot_i:
                    color = ACCENT
                    size = 18.0
                else:
                    color = DOT_IDLE
                    size = 12.0
                overlay.scatter([dx], [y_mid], s=size, color=color, edgecolors="none")

            arrow_x = chip_x + conn_w * 0.88
            if k < active_idx:
                arr_color = ACCENT_SOFT
                arr_size = 24.0
            elif k == active_idx and arrow_phase >= ARROW_HEAD_PHASE:
                arr_color = ACCENT
                arr_size = 34.0
            else:
                arr_color = DOT_IDLE
                arr_size = 22.0
            overlay.scatter(
                [arrow_x],
                [y_mid],
                s=arr_size,
                marker=">",
                color=arr_color,
                edgecolors="none",
            )
            chip_x += conn_w + gap_pad


def new_frame(
    active_step: str, arrow_phase: int = 0
) -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """A blank frame: logo, dotted-arrow advancer, 2 panels, and cytomining footer."""
    fig = plt.figure(figsize=(8.9, 5.05), dpi=110)
    renderer = fig.canvas.get_renderer()

    # Large stethoscope logo next to non-overlapping CytoDxRx wordmark
    if ICON_PATH.exists():
        icon_ax = fig.add_axes((0.012, 0.805, 0.115, 0.185))
        icon_ax.imshow(Image.open(ICON_PATH))
        icon_ax.axis("off")

    cyto = fig.text(0.128, 0.915, "Cyto", fontsize=20, weight="bold", color=SLATE)
    cyto_w = cyto.get_window_extent(renderer).width / fig.bbox.width
    fig.text(
        0.128 + cyto_w + 0.002, 0.915, "DxRx", fontsize=20, weight="bold", color=ACCENT
    )
    fig.text(
        0.128,
        0.855,
        "diagnose & correct plate artifacts (96- & 384-well)",
        fontsize=8.8,
        color=MUTED,
    )

    draw_dotted_advancer(fig, active_step, arrow_phase=arrow_phase)

    plate_axes = fig.add_axes((0.045, 0.125, 0.505, 0.63))
    text_axes = fig.add_axes((0.57, 0.125, 0.41, 0.645))
    text_axes.set_xlim(-0.02, 1.02)
    text_axes.set_ylim(0, 1)
    text_axes.axis("off")
    draw_cytomining_footer(fig)
    return fig, plate_axes, text_axes


def draw_plate(axes: plt.Axes, grid: np.ndarray, title: str, **imshow: object) -> None:
    """Draw the full 16 x 24 (384-well) plate with rows A-P and columns 1-24."""
    axes.imshow(grid, aspect="auto", **imshow)
    axes.set_xticks(range(N_COLUMNS), [str(c + 1) for c in range(N_COLUMNS)])
    axes.set_yticks(range(N_ROWS), [chr(ord("A") + r) for r in range(N_ROWS)])
    axes.tick_params(length=0, labelsize=6.4, colors=MUTED)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(title, fontsize=10.5, loc="left", color="#333333", pad=6)


def draw_values(axes: plt.Axes, grid: np.ndarray, title: str, limit: float) -> None:
    """Draw profile values on a 384-well plate, empty perimeter wells in gray."""
    colormap = mpl.colormaps[DIVERGING].copy()
    colormap.set_bad(EMPTY_WELL)
    draw_plate(axes, grid, title, cmap=colormap, vmin=-limit, vmax=limit)


def draw_keyval_box(
    axes: plt.Axes,
    y_top: float,
    header: str,
    rows: list[tuple[str, str]],
    *,
    fontsize: float = 9.0,
) -> float:
    """Draw a tight warm-tan box auto-sized to its bold-key / regular-value rows."""
    axes.text(
        0.015,
        y_top,
        header,
        fontsize=8.6,
        va="top",
        weight="bold",
        color="white",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": ACCENT, "edgecolor": ACCENT},
    )
    box_top = y_top - 0.085
    line_h = 0.072
    pad_y = 0.032
    box_h = len(rows) * line_h + 2 * pad_y
    box_bottom = box_top - box_h

    renderer = axes.figure.canvas.get_renderer()
    axes_w_px = axes.get_window_extent(renderer).width
    x_text = 0.032
    y = box_top - pad_y
    max_right = 0.35
    for key_part, val_part in rows:
        if key_part:
            t_key = axes.text(
                x_text,
                y,
                key_part,
                fontsize=fontsize,
                va="top",
                weight="bold",
                color=ACCENT_DARK,
                family="monospace",
                zorder=3,
            )
            key_w = t_key.get_window_extent(renderer).width / axes_w_px
        else:
            key_w = 0.0
        val_w = 0.0
        if val_part:
            t_val = axes.text(
                x_text + key_w,
                y,
                val_part,
                fontsize=fontsize,
                va="top",
                weight="normal",
                color="#222222",
                family="monospace",
                zorder=3,
            )
            val_w = t_val.get_window_extent(renderer).width / axes_w_px
        max_right = max(max_right, x_text + key_w + val_w)
        y -= line_h

    box_w = min(0.98, max_right + 0.025)
    patch = FancyBboxPatch(
        (0.012, box_bottom),
        box_w,
        box_h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=BOX_BG,
        edgecolor=BOX_EDGE,
        linewidth=1.2,
        clip_on=False,
        zorder=2,
    )
    axes.add_patch(patch)
    return box_bottom - 0.055


def write_panel(
    axes: plt.Axes,
    heading: str,
    blocks: list[tuple[object, str]],
) -> None:
    """Write tightly spaced heading, text, CLI pills, and key-value boxes."""
    axes.text(0, 0.99, heading, fontsize=13.5, weight="bold", va="top", color=ACCENT)
    y = 0.865
    for content, kind in blocks:
        if kind == "cmd":
            axes.text(
                0,
                y,
                str(content),
                fontsize=9.2,
                va="top",
                weight="bold",
                color="#1f2328",
                family="monospace",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": CODE_BG,
                    "edgecolor": CODE_EDGE,
                    "linewidth": 1.1,
                },
            )
            y -= 0.135
        elif kind == "kvbox":
            header, rows = content  # type: ignore[misc]
            y = draw_keyval_box(axes, y, header, rows)
        elif kind == "gap":
            y -= 0.032
        else:
            text = str(content)
            axes.text(
                0,
                y,
                text,
                fontsize=10.2,
                va="top",
                color=MUTED if kind == "muted" else "#222222",
                weight="bold" if kind == "bold" else "normal",
                linespacing=1.28,
            )
            n_lines = text.count("\n") + 1
            y -= 0.08 * n_lines + 0.026


def to_image(fig: plt.Figure) -> Image.Image:
    """Render a frame and close its figure."""
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def p_value_row(entries: list, artifact: str, label: str) -> tuple[str, str]:
    """Return (bold_key, regular_value) for one artifact row in the discover box."""
    entry = next(e for e in entries if e.technical_artifact == artifact)
    verdict = "proposed" if entry.status == "proposed" else "rejected"
    return (f"{label}: ", f"p={entry.evidence['p_value']:<6.3g} {verdict}")


def ease_in_out(t: float) -> float:
    """Smooth cosine ease-in-out mapping [0, 1] -> [0, 1]."""
    return 0.5 - 0.5 * float(np.cos(np.pi * t))


def crossfade_frames(
    start: Image.Image,
    end: Image.Image,
    n_frames: int = CROSSFADE_FRAMES,
    frame_ms: int = CROSSFADE_MS,
) -> list[tuple[Image.Image, int]]:
    """Generate smooth ease-in-out crossfade frames between two images."""
    return [
        (Image.blend(start, end, ease_in_out(i / (n_frames + 1))), frame_ms)
        for i in range(1, n_frames + 1)
    ]


def hold_with_advancer(
    render_step: object,
    total_ms: int,
) -> list[tuple[Image.Image, int]]:
    """Split a step's hold across 5 dotted-arrow advancer phases."""
    # render_step is a Callable[[int], Image.Image]
    return [
        (render_step(phase), max(100, round(total_ms * weight)))  # type: ignore[operator]
        for phase, weight in enumerate(PHASE_WEIGHTS)
    ]


def stitch_with_crossfades(
    sequences: list[list[tuple[Image.Image, int]]],
) -> list[tuple[Image.Image, int]]:
    """Join step frame sequences with smooth ease-in-out crossfades (including loop)."""
    frames: list[tuple[Image.Image, int]] = []
    for idx, seq in enumerate(sequences):
        frames.extend(seq)
        next_seq = sequences[(idx + 1) % len(sequences)]
        frames.extend(crossfade_frames(seq[-1][0], next_seq[0][0]))
    return frames


def draw_frames(run: dict) -> tuple[list[tuple[Image.Image, int]], list[Image.Image]]:
    """Build all GIF frames (with durations) plus the 5 static carousel slides."""
    feature = strongest_position_feature(run["before"], run["features"])
    before = position_view(run["before"][feature], run["before"], feature)
    after = position_view(run["after"][feature], run["before"], feature)
    removed = position_view(
        run["before"][feature] - run["after"][feature],
        run["before"],
        feature,
        center=False,
    )
    limit = float(np.nanmax(np.abs(before)))
    grades = {
        entry["technical_artifact"]: entry["identifiability"]
        for entry in run["inspection"]["identifiability"]["weakest"]
    }
    rep = run["replicates"].set_index("pairs")
    pos_before = float(rep.loc["other compounds at the same position", "median before"])
    pos_after = float(rep.loc["other compounds at the same position", "median after"])

    def render_problem(phase: int = 0) -> Image.Image:
        fig, plate, text = new_frame("problem", arrow_phase=phase)
        draw_values(
            plate, before, f"384-well plate: {feature} (median of 8 plates)", limit
        )
        write_panel(
            text,
            "The problem",
            [
                (
                    "A well's profile reflects plate position\n"
                    "and confluence, not only its perturbation.",
                    "",
                ),
                (
                    "Works on 96- & 384-well plates, whether\n"
                    "controls sit on edges or randomly inside.",
                    "muted",
                ),
                (
                    (
                        "experiment.yaml",
                        [
                            ("plate_format: ", "384  # or 96"),
                            ("profiles: ", "profiles/*.parquet"),
                            ("exclude_features: ", "['*_Location_*']"),
                        ],
                    ),
                    "kvbox",
                ),
            ],
        )
        return to_image(fig)

    def render_inspect(phase: int = 0) -> Image.Image:
        fig, plate, text = new_frame("inspect", arrow_phase=phase)
        draw_plate(
            plate,
            role_grid(run["platemap"]),
            "384-well platemap (gold = DMSO, gray = empty border)",
            cmap=ListedColormap(list(ROLE_COLORS.values())),
            vmin=0,
            vmax=2,
        )
        for column in (1, 22):
            plate.text(
                column,
                7.5,
                "DMSO",
                rotation=90,
                ha="center",
                va="center",
                fontsize=7.3,
                weight="bold",
                color="#333333",
            )
        plate.text(
            11.5,
            7.5,
            "264 compounds +\n16 random interior DMSO\n(4 plate layouts)",
            ha="center",
            va="center",
            fontsize=9.2,
            color="white",
            weight="bold",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#505060", "alpha": 0.8},
        )
        write_panel(
            text,
            "Inspect design separability",
            [
                ("$ cytodxrx inspect experiment.yaml", "cmd"),
                ("Reads platemaps only (before feature values):", ""),
                (
                    (
                        "identifiability grades",
                        [
                            ("control_column: ", grades["control_column_offset"]),
                            ("control_interior: ", grades["control_interior_offset"]),
                            ("tilt: ", grades["tilt"]),
                        ],
                    ),
                    "kvbox",
                ),
                (
                    "Random interior DMSO unlocks\ncontrol_interior by design.",
                    "bold",
                ),
            ],
        )
        return to_image(fig)

    def render_discover(phase: int = 0) -> Image.Image:
        fig, plate, text = new_frame("discover", arrow_phase=phase)
        draw_values(plate, removed, "fitted per-well shift (removed)", limit)
        write_panel(
            text,
            "Discover & fit sequentially",
            [
                ("$ cytodxrx discover experiment.yaml", "cmd"),
                ("B=999 permutation tests in MAD-scaled units:", ""),
                (
                    (
                        "permutation test results",
                        [
                            p_value_row(
                                run["entries"], "control_column_offset", "control_col"
                            ),
                            p_value_row(
                                run["entries"],
                                "control_interior_offset",
                                "control_int",
                            ),
                            p_value_row(run["entries"], "tilt", "tilt"),
                            p_value_row(run["entries"], "cell_count", "cell_count"),
                        ],
                    ),
                    "kvbox",
                ),
                ("Writes report.html, plan YAML & shift tables.", "muted"),
            ],
        )
        return to_image(fig)

    def render_review(phase: int = 0) -> Image.Image:
        fig, plate, text = new_frame("review", arrow_phase=phase)
        plate.set_xlim(-0.02, 1.02)
        plate.set_ylim(0, 1)
        plate.axis("off")
        draw_keyval_box(
            plate,
            0.98,
            "correction_plan.yaml",
            [
                ("- technical_artifact: ", "control_column_offset"),
                ("  status: ", "approved"),
                ("- technical_artifact: ", "control_interior_offset"),
                ("  status: ", "approved"),
                ("- technical_artifact: ", "tilt"),
                ("  identifiability: ", "under_assumption"),
                ("  acknowledged_assumptions: ", "true"),
                ("  status: ", "approved"),
                ("- technical_artifact: ", "cell_count"),
                ("  status: ", "rejected"),
            ],
            fontsize=8.6,
        )
        write_panel(
            text,
            "Human review gate",
            [
                ("Inspect report.html (plate heatmaps, p-values,", ""),
                ("replicates), then edit correction_plan.yaml:", ""),
                ("gap", "gap"),
                ("• Approve desired entries", ""),
                ("• Acknowledge any under_assumption", ""),
                ("• not_identifiable entries are blocked", "muted"),
                ("gap", "gap"),
                ("Nothing is applied without approval.", "bold"),
            ],
        )
        return to_image(fig)

    def render_apply(weight: float, *, is_final: bool) -> Image.Image:
        fig, plate, text = new_frame("apply", arrow_phase=0)
        draw_values(
            plate,
            (1.0 - weight) * before + weight * after,
            "after CytoDxRx" if is_final else "applying shift ...",
            limit,
        )
        write_panel(
            text,
            "Apply & preserve biology",
            [
                ("$ cytodxrx apply plan.yaml profiles.parquet", "cmd"),
                (
                    "One shift per (Plate, Well, Feature) in\n"
                    "original units for wells & single-cell Parquet.",
                    "",
                ),
                (
                    (
                        "phenotypic signal preserved",
                        [
                            (
                                "position bias corr: ",
                                f"{pos_before:.2f} -> {pos_after:.2f}",
                            ),
                            ("compound biology: ", "intact (same scale)"),
                            ("outputs: ", "corrected.parquet"),
                            ("         ", "+ .provenance.json"),
                        ],
                    ),
                    "kvbox",
                ),
            ],
        )
        return to_image(fig)

    # Render each step with its 5-phase dotted-arrow advancer + smooth crossfades.
    step_sequences = [
        hold_with_advancer(render_problem, HOLD["problem"]),
        hold_with_advancer(render_inspect, HOLD["inspect"]),
        hold_with_advancer(render_discover, HOLD["discover"]),
        hold_with_advancer(render_review, HOLD["review"]),
        [
            (
                render_apply(
                    ease_in_out(k / APPLY_TRANSITION_FRAMES),
                    is_final=(k == APPLY_TRANSITION_FRAMES),
                ),
                APPLY_HOLD_MS if k == APPLY_TRANSITION_FRAMES else APPLY_TRANSITION_MS,
            )
            for k in range(APPLY_TRANSITION_FRAMES + 1)
        ],
    ]
    frames = stitch_with_crossfades(step_sequences)
    slides = [seq[0][0] for seq in step_sequences[:-1]] + [step_sequences[-1][-1][0]]
    return frames, slides


def save_gif(frames: list[tuple[Image.Image, int]], path: Path) -> None:
    """Save the frames as a looping GIF that shares one palette."""
    # Sample keyframes + transition frames to build a compact shared palette.
    sample = [frames[i][0] for i in range(0, len(frames), max(1, len(frames) // 16))]
    strip = Image.new("RGB", (sum(image.width for image in sample), sample[0].height))
    x = 0
    for image in sample:
        strip.paste(image, (x, 0))
        x += image.width
    palette = strip.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    images = [
        image.quantize(palette=palette, dither=Image.Dither.NONE) for image, _ in frames
    ]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=[duration for _, duration in frames],
        loop=0,
        optimize=True,
    )


def save_slides(slides: list[Image.Image], directory: Path) -> None:
    """Write individual PNG slides for the interactive Sphinx docs carousel."""
    directory.mkdir(parents=True, exist_ok=True)
    for k, image in enumerate(slides):
        image.save(directory / f"slide_{k}.png", optimize=True)


def main() -> None:
    """Run the 384-well example and write the GIF plus interactive carousel slides."""
    with tempfile.TemporaryDirectory() as folder:
        run = run_384_example(Path(folder))
    frames, slides = draw_frames(run)
    save_gif(frames, OUTPUT)
    save_slides(slides, SLIDES_DIR)
    print(f"wrote {OUTPUT} ({len(frames)} frames) and {len(slides)} slides")


if __name__ == "__main__":
    main()
