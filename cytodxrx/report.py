"""The HTML report that a person reads before approving a correction plan.

The report is one self-contained HTML file: a table of the entries, the
limitations that inspect found, and for each artifact its evidence, its notes, its
parameters and a drawing of its size at every well position.
Two drawings show how much the wells still differ by position before and after
the corrections that discover applied, and the checks after correcting show
every test run again on the corrected values and how alike pairs of wells are
before and after.
"""

import base64
import html
import io
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

# figures are drawn on Figure objects, never through pyplot, so that writing a
# report leaves the caller's plotting backend and open figures alone
from matplotlib.figure import Figure

from cytodxrx.correction_pipeline import found
from cytodxrx.group_statistics import center_within_groups
from cytodxrx.plate import row_label
from cytodxrx.replicate_check import PAIR_KINDS

if TYPE_CHECKING:
    from cytodxrx.correction_pipeline import ArtifactResult
    from cytodxrx.discover import DiscoveryResult
    from cytodxrx.plan.correction_plan import PlanEntry

_STYLE = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 980px;
       padding: 0 1rem; color: #1f2933; background: #fff; line-height: 1.45; }
h1 { font-size: 1.6rem; } h3 { margin-top: 1.4rem; }
h2 { margin-top: 2.2rem; border-bottom: 1px solid #d9dee5; }
table { border-collapse: collapse; margin: 0.8rem 0; font-size: 0.92rem; }
th, td { border: 1px solid #d9dee5; padding: 0.3rem 0.6rem; text-align: left; }
th { background: #f3f5f8; }
.proposed { color: #1d6b3a; font-weight: 600; } .rejected { color: #8a3b12; }
.note { color: #52606d; font-size: 0.9rem; }
img { max-width: 100%; }
"""


def _png(figure: Figure) -> str:
    """Return a figure as an inline PNG image tag."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="plate drawing" src="data:image/png;base64,{data}">'


def _position_grid(
    size: np.ndarray, rows: np.ndarray, columns: np.ndarray, n_rows: int, n_columns: int
) -> np.ndarray:
    """Average a value per well position over plates; NaN where no well is."""
    grid = np.full((n_rows, n_columns), np.nan)
    frame = pd.DataFrame({"row": rows, "column": columns, "size": size})
    for (row, column), value in frame.groupby(["row", "column"])["size"].mean().items():
        grid[row, column - 1] = value
    return grid


def _plate_drawing(grids: dict[str, np.ndarray], label: str) -> str:
    """Draw one or more plate grids side by side with a shared color scale."""
    top = max(
        np.nanmax(grid) if np.isfinite(grid).any() else 0.0 for grid in grids.values()
    )
    figure = Figure(figsize=(5.2 * len(grids), 3.4))
    axes = figure.subplots(1, len(grids), squeeze=False)
    for axis, (title, grid) in zip(axes[0], grids.items(), strict=True):
        image = axis.imshow(
            grid, cmap="viridis", vmin=0, vmax=top or 1.0, aspect="auto"
        )
        n_rows, n_columns = grid.shape
        axis.set_xticks(
            range(n_columns), labels=[str(c + 1) for c in range(n_columns)], fontsize=6
        )
        axis.set_yticks(
            range(n_rows), labels=[row_label(r) for r in range(n_rows)], fontsize=6
        )
        axis.set_title(title, fontsize=9)
    figure.colorbar(image, ax=axes[0].tolist(), label=label, shrink=0.85)
    return _png(figure)


def _table(frame: pd.DataFrame) -> str:
    """Render a small table as HTML."""
    return frame.to_html(
        index=False, border=0, float_format=lambda x: f"{x:.4g}", escape=True
    )


@dataclass(frozen=True)
class _Positions:
    """What the drawings need: wells in use, standardizing spread, positions."""

    in_use: np.ndarray
    usable: np.ndarray
    spread: np.ndarray
    plates: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    n_rows: int
    n_columns: int

    def shared_effect(self, values: np.ndarray) -> np.ndarray:
        """Return the size of the mean plate-centered profile at each position.

        Values are standardized per feature and centered on each plate; the mean
        over plates at a position keeps what the plates share there, and its root
        mean square over features is its size.
        """
        standardized = (
            values[np.ix_(self.in_use, self.usable)] / self.spread[self.usable]
        )
        centered = center_within_groups(standardized, self.plates)
        frame = pd.DataFrame(centered)
        frame["row"], frame["column"] = self.rows, self.columns
        means = frame.groupby(["row", "column"]).mean()
        grid = np.full((self.n_rows, self.n_columns), np.nan)
        for (row, column), mean in zip(means.index, means.to_numpy(), strict=True):
            grid[row, column - 1] = np.sqrt(np.mean(mean**2))
        return grid

    def shift_size(self, shift: np.ndarray) -> np.ndarray:
        """Return the mean size of a correction at each position."""
        size = np.sqrt(
            np.mean((shift[:, self.usable] / self.spread[self.usable]) ** 2, axis=1)
        )
        return _position_grid(
            size[self.in_use], self.rows, self.columns, self.n_rows, self.n_columns
        )


def _positions(result: "DiscoveryResult") -> _Positions:
    """Collect what the drawings need from a discover run."""
    run = result.run
    context = run.context
    in_use = context.role != "empty"
    original = result.profiles[run.features].to_numpy(dtype=float)
    spread = np.nanstd(np.where(in_use[:, None], original, np.nan), axis=0)
    usable = run.finite_features & (spread > 0)
    return _Positions(
        in_use=in_use,
        usable=usable,
        spread=np.where(usable, spread, 1.0),
        plates=context.plate[in_use],
        rows=context.row[in_use],
        columns=context.column[in_use],
        n_rows=context.n_rows,
        n_columns=context.n_columns,
    )


def _header(result: "DiscoveryResult") -> list[str]:
    """Return the title, the summary sentence and the table of entries."""
    plan = result.plan
    rules = plan.decision_rules
    summary = pd.DataFrame(
        [
            {
                "technical artifact": entry.technical_artifact,
                "found": "yes" if entry.found else "no",
                "statistic": entry.evidence["statistic"],
                "null mean": entry.evidence["null_mean"],
                "p-value": entry.evidence["p_value"],
                "identifiability": entry.identifiability.replace("_", " "),
                "status": entry.status,
            }
            for entry in plan.entries
        ]
    )
    run_id = html.escape(str(plan.run_id))
    version = html.escape(plan.software_version)
    adjustment = html.escape(rules.get("cell_count_adjustment", "none"))
    n_plates = len(plan.experiment["plates"])
    header = f"""<!doctype html><html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>CytoDxRx report</title><style>{_STYLE}</style></head><body>
<h1>CytoDxRx report</h1>
<p>Run <code>{run_id}</code>. This report belongs to the
<code>correction_plan.yaml</code> with the same <code>run_id</code>; if they
differ, run discover again.</p>
<p>CytoDxRx {version}; {plan.experiment["wells"]} wells on {n_plates} plates,
{plan.experiment["features"]} features. A test finds an artifact when its p-value
is below {rules["significance_level"]} ({rules["n_permutations"]} permutations).</p>
<p>Cell count adjustment: <strong>{adjustment}</strong>. Adjusting for cell count
is off by default, because a compound's effect on cell number is often its
biology; turn it on with <code>cell_count_adjustment</code> in the experiment
file, knowing its flaws (see the cell_count section).</p>
<p>Approve or reject each entry by changing its <code>status</code> in
<code>correction_plan.yaml</code>, then run <code>cytodxrx apply</code>.</p>"""
    parts = [
        header,
        "<h2>Entries</h2>",
        _table(summary),
    ]
    parts += [
        f"<p class='note'>{html.escape(name)}: {html.escape(reason)}</p>"
        for name, reason in rules.get("skipped", {}).items()
    ]
    return parts


def _before_and_after(result: "DiscoveryResult", positions: _Positions) -> list[str]:
    """Return the drawing of the shared position effect before and after."""
    original = np.nan_to_num(result.profiles[result.run.features].to_numpy(dtype=float))
    grids = {
        "before": positions.shared_effect(original),
        "after the applied corrections": positions.shared_effect(
            result.run.corrected_values
        ),
    }
    return [
        "<h2>Position effects before and after</h2>",
        "<p>What the plates share at each well position: features are standardized, "
        "each plate is centered, the profiles at a position are averaged over all "
        "plates, and the root mean square over features of that average is drawn. "
        "Compound effects differ between layouts and mostly average out, so a "
        "pattern of rows or columns is a position effect.</p>",
        _plate_drawing(grids, "size"),
    ]


def _detection_after(result: "DiscoveryResult") -> list[str]:
    """Return the table of every test before and after the applied corrections."""
    rows, notes = [], []
    for artifact in result.run.results:
        before, after = artifact.evidence, artifact.evidence_after
        if after is None:
            continue
        name = artifact.technical_artifact
        rows.append(
            {
                "technical artifact": name,
                "applied": "yes" if artifact.applied else "no",
                "statistic before": before.statistic,
                "p-value before": before.p_value if before.tested else "not tested",
                "statistic after": after.statistic,
                "p-value after": after.p_value if after.tested else "not tested",
            }
        )
        if artifact.applied and found(after):
            notes.append(
                f"{name} is still found after its correction: the correction "
                "did not remove all of it."
            )
        elif not found(before) and found(after):
            notes.append(
                f"{name} is found only after the other corrections: they may "
                "have added it, or uncovered it."
            )
    if not rows:
        return []
    return [
        "<h3>Tests on the corrected values</h3>",
        "<p>Every test runs again on the values left by all the applied "
        "corrections. A correction fitted on these wells removes what its own "
        "test measures, so a large p-value after an applied correction is "
        "expected and proves nothing; what matters is a test that still finds "
        "its artifact after it was corrected, or one that finds an artifact only "
        "after the other corrections.</p>",
        _table(pd.DataFrame(rows)),
        *(f"<p class='note'>{html.escape(note)}</p>" for note in notes),
    ]


def _replicates(replicates: pd.DataFrame) -> list[str]:
    """Return the table of how alike pairs of wells are before and after."""
    parts = [
        "<h3>Do the corrections keep biology?</h3>",
        "<p>The median correlation of pairs of compound wells, before and after "
        "the applied corrections. Replicates at other positions share their "
        "compound and not their position, so corrections that keep biology keep "
        "them alike. Other compounds at the same position share only the "
        "position effect, so corrections that remove it bring them towards 0. "
        "Replicates at the same position share both, so they cannot tell the "
        "two apart.</p>",
        _table(replicates),
    ]
    by_kind = replicates.set_index("pairs")
    other_positions = by_kind.loc[PAIR_KINDS[0]]
    if not other_positions["count"]:
        parts.append(
            "<p class='note'>No compound is at two positions, so this design "
            "cannot show whether the corrections keep biology: what replicates "
            "lose may be biology or the position effect of their plates. That the "
            "corrections keep biology rests on the assumption that compounds are "
            "placed independently of position.</p>"
        )
    elif other_positions["median after"] < other_positions["median before"]:
        parts.append(
            "<p class='note'>Replicates at other positions are less alike after "
            "correcting: the corrections may have removed some biology, or a "
            "position effect that the replicates' positions shared.</p>"
        )
    others = by_kind.loc[PAIR_KINDS[2]]
    if others["count"] and abs(others["median after"]) > abs(others["median before"]):
        parts.append(
            "<p class='note'>Other compounds at the same position are further "
            "from 0 after correcting: the corrections may have over-corrected, "
            "or added a position effect.</p>"
        )
    return parts


def _checks_after(result: "DiscoveryResult") -> list[str]:
    """Return the checks that compare the profiles before and after correcting."""
    return [
        "<h2>Checks after correcting</h2>",
        *_detection_after(result),
        *_replicates(result.replicates),
    ]


def _limitations(inspection: dict) -> list[str]:
    """Return the limitations of the design that inspect found."""
    limitations = inspection["limitations"]
    parts = ["<h2>Limitations of the design</h2>"]
    differences = pd.DataFrame(limitations["control_well_differences"])
    if differences.empty:
        parts.append("<p>No platemap column differs between the control wells.</p>")
    else:
        parts += [
            "<p>The control wells differ in these platemap columns, so they may not "
            "hold the same biology, which grades of <em>by design</em> assume:</p>",
            _table(differences),
        ]
    order = pd.DataFrame(limitations["identifier_order"]["plate_layouts"])
    flagged = order[order["follows_identifier_order"]] if not order.empty else order
    if flagged.empty:
        parts.append("<p>No plate layout places its compounds in identifier order.</p>")
    else:
        parts += [
            "<p>These plate layouts place compounds in the order of their "
            "identifiers, which weakens the assumption that compounds are placed "
            "independently of position:</p>",
            _table(flagged),
        ]
    if "labels" in limitations:
        column = html.escape(limitations["labels"]["label_column"])
        parts += [
            f"<p>Test of the label column {column}:</p>",
            _table(pd.DataFrame(limitations["labels"]["tests"])),
        ]
    return parts


def _entry(
    entry: "PlanEntry", artifact: "ArtifactResult", positions: _Positions
) -> list[str]:
    """Return the section of one artifact: evidence, notes, parameters, drawing."""
    css = "proposed" if entry.status == "proposed" else "rejected"
    evidence = entry.evidence
    assumes = (
        f"; assumes that {html.escape('; '.join(entry.assumptions))}."
        if entry.assumptions
        else "."
    )
    parts = [
        f"<h2>{html.escape(entry.technical_artifact)}</h2>",
        f"<p><span class='{css}'>{entry.status}</span>. "
        f"{html.escape(evidence['description'])}: {evidence['statistic']:.4g} against "
        f"{evidence['null_mean']:.4g} when shuffled, "
        f"p = {evidence['p_value']:.3g}.</p>",
        f"<p>Identifiability: {entry.identifiability.replace('_', ' ')}{assumes}</p>",
    ]
    if entry.applied_before:
        parts.append(
            f"<p class='note'>Fitted after: {', '.join(entry.applied_before)}.</p>"
        )
    parts += [f"<p class='note'>{html.escape(note)}</p>" for note in entry.notes]
    for title, table in artifact.parameters.items():
        if title == "slopes":
            parts += [
                "<p>Slopes of the features on the log cell count:</p>",
                _table(table["slope"].describe().to_frame().T),
            ]
        elif title != "map":
            parts += [f"<p>{html.escape(title.capitalize())}:</p>", _table(table)]
    if artifact.shift is not None:
        grid = positions.shift_size(artifact.shift)
        parts.append(_plate_drawing({"size of the correction": grid}, "size"))
    return parts


def build_report(result: "DiscoveryResult") -> str:
    """Build the HTML report of a discover run.

    Parameters
    ----------
    result : cytodxrx.discover.DiscoveryResult
        The output of `cytodxrx.discover.discover_corrections`.

    Returns
    -------
    str
        A self-contained HTML document.
    """
    positions = _positions(result)
    parts = _header(result)
    parts += _before_and_after(result, positions)
    parts += _checks_after(result)
    parts += _limitations(result.inspection)
    for entry, artifact in zip(result.plan.entries, result.run.results, strict=True):
        parts += _entry(entry, artifact, positions)
    parts.append("</body></html>")
    return "\n".join(parts)


def write_report(result: "DiscoveryResult", path: str | Path) -> None:
    """Write the HTML report of a discover run.

    Parameters
    ----------
    result : cytodxrx.discover.DiscoveryResult
        The output of `cytodxrx.discover.discover_corrections`.
    path : str or pathlib.Path
        The HTML file to write.
    """
    Path(path).write_text(build_report(result), encoding="utf-8")
