"""Draw docs/_static/overview.gif, the animation at the top of the README.

The animation runs CytoDxRx on the simulated screen of the README's toy example
(eight plates, four plate layouts, a planted row-plus-column tilt) and shows,
one frame per step, what each step does and finds. Every number and plate drawn
comes from that run, so rerun this script after a change to the package:

    uv run python docs/make_overview_gif.py
"""

import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from PIL import Image

from cytodxrx.discover import discover_corrections
from cytodxrx.experiment_file import read_experiment_file
from cytodxrx.inspect_design import inspect_experiment
from cytodxrx.plan.apply import apply_correction_plan
from cytodxrx.simulation import PlantedArtifacts, write_simulated_experiment

OUTPUT = Path(__file__).parent / "_static" / "overview.gif"
STEPS = ["inspect", "discover", "review", "apply"]
N_ROWS, N_COLUMNS = 8, 12
PLATE_KEY = ["Metadata_Plate", "Metadata_Well"]

# Colors: a diverging map for profile values, and one color per well role.
DIVERGING = "RdBu_r"
ACCENT = "#1f5f99"
MUTED = "#8a8a8a"
EMPTY_WELL = "#eeeeee"
ROLE_COLORS = {"empty": EMPTY_WELL, "control": "#f2b134", "compound": "#4f8fc0"}

# Milliseconds each frame stays on screen.
HOLD = {"problem": 4000, "inspect": 5500, "discover": 5000, "review": 4000}
APPLY_TRANSITION_FRAMES = 10
APPLY_TRANSITION_MS = 120
APPLY_HOLD_MS = 4500


def run_toy_example(folder: Path) -> dict:
    """Run every step of the README's toy example and keep what the frames draw."""
    experiment = read_experiment_file(
        write_simulated_experiment(folder, PlantedArtifacts(tilt=1.0))
    )
    inspection = inspect_experiment(experiment)
    result = discover_corrections(experiment, folder / "out")
    plan = result.plan_path
    text = plan.read_text().replace("status: proposed", "status: approved")
    text = text.replace(
        "acknowledged_assumptions: false", "acknowledged_assumptions: true"
    )
    plan.write_text(text)
    corrected, _ = apply_correction_plan(plan, result.profiles)
    platemap = pd.read_csv(folder / "platemaps" / "layout_0.csv")
    return {
        "inspection": inspection,
        "entries": result.plan.entries,
        "features": result.run.features,
        "before": result.profiles,
        "after": corrected,
        "platemap": platemap,
    }


def well_grid(values: pd.Series) -> np.ndarray:
    """Put values indexed by well name (A01 ... H12) on an 8 x 12 grid."""
    grid = np.full((N_ROWS, N_COLUMNS), np.nan)
    for well, value in values.items():
        grid[ord(well[0]) - ord("A"), int(well[1:]) - 1] = value
    return grid


def position_view(
    values: pd.Series, reference: pd.DataFrame, feature: str, *, center: bool = True
) -> np.ndarray:
    """Values of one feature by well position, in the units of the uncorrected plates.

    Each well's value is divided by its plate's scale (1.4826 times the MAD of the
    uncorrected ``reference`` profiles) and, when ``center``, first has the
    plate's median taken away; the median over plates is drawn. Every panel uses
    the same scale, so the panels differ only by what was corrected. Compounds sit
    at different positions in each plate layout, so the median over plates
    averages their effects away and leaves what position adds.
    """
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


def new_frame(active_step: str | None) -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """A blank frame: title, the four steps (the active one highlighted), two panels."""
    fig = plt.figure(figsize=(9, 4.6), dpi=100)
    fig.text(0.03, 0.92, "CytoDxRx", fontsize=20, weight="bold", color="#222222")
    fig.text(
        0.03,
        0.86,
        "diagnose and correct technical artifacts in image-based profiles",
        fontsize=11,
        color=MUTED,
    )
    # Place the steps left to right, each one a fixed gap after the last.
    x = 0.52
    renderer = fig.canvas.get_renderer()
    for k, step in enumerate(STEPS):
        is_active = step == active_step
        chip = fig.text(
            x,
            0.92,
            f"{k + 1} {step}",
            fontsize=11,
            weight="bold" if is_active else "normal",
            color="white" if is_active else MUTED,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": ACCENT if is_active else "white",
                "edgecolor": ACCENT if is_active else "#cccccc",
            },
        )
        x += chip.get_window_extent(renderer).width / fig.bbox.width + 0.035
    plate_axes = fig.add_axes((0.05, 0.08, 0.46, 0.66))
    text_axes = fig.add_axes((0.55, 0.08, 0.42, 0.66))
    text_axes.axis("off")
    return fig, plate_axes, text_axes


def draw_plate(axes: plt.Axes, grid: np.ndarray, title: str, **imshow: object) -> None:
    """Draw an 8 x 12 plate with row letters and column numbers."""
    axes.imshow(grid, **imshow)
    axes.set_xticks(range(N_COLUMNS), [str(c + 1) for c in range(N_COLUMNS)])
    axes.set_yticks(range(N_ROWS), [chr(ord("A") + r) for r in range(N_ROWS)])
    axes.tick_params(length=0, labelsize=8, colors=MUTED)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(title, fontsize=11, loc="left", color="#333333")


def draw_values(axes: plt.Axes, grid: np.ndarray, title: str, limit: float) -> None:
    """Draw profile values on a plate, empty wells in gray."""
    colormap = mpl.colormaps[DIVERGING].copy()
    colormap.set_bad(EMPTY_WELL)
    draw_plate(axes, grid, title, cmap=colormap, vmin=-limit, vmax=limit)


def write_text(axes: plt.Axes, heading: str, lines: list[tuple[str, str]]) -> None:
    """Write a heading and lines of (text, style) in the right panel."""
    axes.text(0, 1, heading, fontsize=14, weight="bold", va="top", color=ACCENT)
    y = 0.84
    for text, style in lines:
        axes.text(
            0,
            y,
            text,
            fontsize=11.5,
            va="top",
            color=MUTED if style == "muted" else "#222222",
            weight="bold" if style == "bold" else "normal",
            family="monospace" if style == "code" else None,
            wrap=True,
        )
        y -= 0.115 if text else 0.06


def to_image(fig: plt.Figure) -> Image.Image:
    """Render a frame and close its figure."""
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def p_value_line(entries: list, artifact: str, label: str) -> str:
    """One line of the discover frame: an artifact, its p-value and its status."""
    entry = next(e for e in entries if e.technical_artifact == artifact)
    verdict = "proposed" if entry.status == "proposed" else "not corrected"
    return f"{label:<16} p={entry.evidence['p_value']:<6.3g}{verdict}"


def draw_frames(run: dict) -> list[tuple[Image.Image, int]]:
    """Every frame of the animation, with how long it stays on screen."""
    feature = strongest_position_feature(run["before"], run["features"])
    before = position_view(run["before"][feature], run["before"], feature)
    after = position_view(run["after"][feature], run["before"], feature)
    # what the corrections take away from each well, scaled and then aggregated
    removed = position_view(
        run["before"][feature] - run["after"][feature],
        run["before"],
        feature,
        center=False,
    )
    limit = float(np.nanmax(np.abs(before)))
    grades = {
        entry["technical_artifact"]: entry["identifiability"].replace("_", " ")
        for entry in run["inspection"]["identifiability"]["weakest"]
    }
    frames = []

    fig, plate, text = new_frame(None)
    draw_values(plate, before, f"feature {feature}, median over 8 plates", limit)
    write_text(
        text,
        "The problem",
        [
            ("A well's profile reflects where it", ""),
            ("sat on the plate, not only what", ""),
            ("was in it.", ""),
            ("", ""),
            ("This row-plus-column tilt is", "muted"),
            ("technical, not biology.", "muted"),
        ],
    )
    frames.append((to_image(fig), HOLD["problem"]))

    fig, plate, text = new_frame("inspect")
    draw_plate(
        plate,
        role_grid(run["platemap"]),
        "platemap of plate P00",
        cmap=ListedColormap(list(ROLE_COLORS.values())),
        vmin=0,
        vmax=2,
    )
    for column in (1, 10):
        plate.text(
            column, 3.5, "DMSO", rotation=90, ha="center", va="center", fontsize=9
        )
    plate.text(
        5.5,
        3.5,
        "64 compounds,\nplaced differently\nin each of 4 layouts",
        ha="center",
        va="center",
        fontsize=11,
        color="white",
    )
    write_text(
        text,
        "Inspect the plate design",
        [
            ("Can position be told apart from", ""),
            ("biology? Platemaps only.", ""),
            ("", ""),
            (f"control column    {grades['control_column_offset']}", "code"),
            (f"tilt              {grades['tilt']}", "code"),
            (f"control interior  {grades['control_interior_offset']}", "code"),
            ("", ""),
            ("Not identifiable: never corrected.", "bold"),
        ],
    )
    frames.append((to_image(fig), HOLD["inspect"]))

    fig, plate, text = new_frame("discover")
    draw_values(plate, removed, "what the corrections remove", limit)
    write_text(
        text,
        "Discover artifacts",
        [
            ("Test each artifact on the profiles", ""),
            ("and fit a correction.", ""),
            ("", ""),
            (p_value_line(run["entries"], "tilt", "tilt"), "code"),
            (
                p_value_line(run["entries"], "control_column_offset", "control column"),
                "code",
            ),
            (p_value_line(run["entries"], "cell_count", "cell count"), "code"),
        ],
    )
    frames.append((to_image(fig), HOLD["discover"]))

    fig, plate, text = new_frame("review")
    plate.axis("off")
    plate.text(
        0.02,
        0.85,
        "# correction_plan.yaml\n"
        "- technical_artifact: tilt\n"
        "  status: approved\n"
        "- technical_artifact:\n"
        "    control_column_offset\n"
        "  status: approved\n"
        "- technical_artifact: cell_count\n"
        "  status: rejected",
        family="monospace",
        fontsize=12,
        va="top",
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f6f8fa", "edgecolor": "#ddd"},
    )
    write_text(
        text,
        "A person reviews",
        [
            ("Each correction is approved or", ""),
            ("rejected in the plan, after", ""),
            ("reading the report.", ""),
            ("", ""),
            ("Nothing is applied without it.", "bold"),
        ],
    )
    frames.append((to_image(fig), HOLD["review"]))

    for k in range(APPLY_TRANSITION_FRAMES + 1):
        weight = k / APPLY_TRANSITION_FRAMES
        fig, plate, text = new_frame("apply")
        draw_values(
            plate,
            (1 - weight) * before + weight * after,
            "after" if k == APPLY_TRANSITION_FRAMES else "applying ...",
            limit,
        )
        write_text(
            text,
            "Apply approved corrections",
            [
                ("One shift per well and feature,", ""),
                ("in original units, added to", ""),
                ("well-level or single-cell profiles.", "bold"),
                ("", ""),
                ("Same feature, same color scale:", "muted"),
                ("the tilt is gone.", "muted"),
            ],
        )
        is_last = k == APPLY_TRANSITION_FRAMES
        frames.append(
            (to_image(fig), APPLY_HOLD_MS if is_last else APPLY_TRANSITION_MS)
        )
    return frames


def save_gif(frames: list[tuple[Image.Image, int]], path: Path) -> None:
    """Save the frames as a looping GIF that shares one palette."""
    # One palette for all frames, from a strip of every frame side by side.
    strip = Image.new(
        "RGB", (sum(image.width for image, _ in frames), frames[0][0].height)
    )
    x = 0
    for image, _ in frames:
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


def main() -> None:
    """Run the toy example and write docs/_static/overview.gif."""
    with tempfile.TemporaryDirectory() as folder:
        run = run_toy_example(Path(folder))
    save_gif(draw_frames(run), OUTPUT)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
