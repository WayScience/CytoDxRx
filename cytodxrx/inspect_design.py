"""The inspect step: what the plate design can separate from biology.

`inspect_experiment` reads the platemaps of an experiment, grades every position
effect, and reports what can break the assumptions behind the grades.
It needs no profiles.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from cytodxrx import __version__
from cytodxrx.compound_placement import (
    check_identifier_order_against_position,
    check_labels_against_position,
    labels_from_platemaps,
)
from cytodxrx.decision_rules import (
    MIN_CONTROL_WELLS_FOR_CELL_COUNT,
    MIN_INTERIOR_CONTROLS_PER_LAYOUT,
    SIGNIFICANCE_LEVEL,
)
from cytodxrx.design import PLATE, build_experiment_design, read_platemaps
from cytodxrx.experiment import Experiment
from cytodxrx.experiment_file import ExperimentFile
from cytodxrx.plate_layout import count_compound_replicates, find_plate_layouts
from cytodxrx.position_effect_identifiability import (
    biology_by_well,
    control_wells_by_platemap,
    find_control_well_differences,
    grade_position_effect_identifiability,
    weakest_grade_by_artifact,
)


def _read_experiment(
    experiment_file: ExperimentFile,
) -> tuple[dict[str, pd.DataFrame], Experiment]:
    """Read the platemaps once, and build the experiment from them."""
    barcodes, platemaps = read_platemaps(
        experiment_file.barcode_file,
        experiment_file.platemap_dir,
        experiment_file.barcode_columns,
    )
    design = build_experiment_design(
        barcodes,
        platemaps,
        experiment_file.plate_format,
        experiment_file.barcode_columns,
        experiment_file.platemap_columns,
    )
    return platemaps, Experiment(
        plate_format=experiment_file.plate_format, design=design
    )


def _biology(
    experiment_file: ExperimentFile,
    platemaps: dict[str, pd.DataFrame],
    experiment: Experiment,
) -> tuple[pd.DataFrame, list[str], str, dict[tuple[str, str], str]]:
    """Find the biology columns and the kind of cells of every well.

    Returns the control-well differences, the biology columns, where they came
    from (named in the experiment file, or inferred from the controls), and the
    kind of each well keyed on platemap name and canonical well name.
    """
    columns = experiment_file.platemap_columns
    ignored = tuple(
        name
        for name in (columns.compound, columns.solvent, columns.role)
        if name is not None
    )
    control_differences = find_control_well_differences(
        platemaps, columns.well, control_wells_by_platemap(experiment), ignored
    )
    if experiment_file.biology_columns is None:
        biology_columns = sorted(set(control_differences["platemap_column"]))
        biology_source = "inferred: the platemap columns that differ among controls"
    else:
        biology_columns = list(experiment_file.biology_columns)
        biology_source = "named in the experiment file"
    missing = sorted(
        {
            column
            for column in biology_columns
            if not any(column in platemap.columns for platemap in platemaps.values())
        }
    )
    if missing:
        msg = f"biology_columns {missing} are not columns of any platemap"
        raise ValueError(msg)
    kinds = biology_by_well(platemaps, columns.well, biology_columns)
    return control_differences, biology_columns, biology_source, kinds


def kinds_of_cells(experiment_file: ExperimentFile) -> dict[tuple[str, str], str]:
    """Return the kind of cells of every well, as inspect grades with it.

    Parameters
    ----------
    experiment_file : cytodxrx.experiment_file.ExperimentFile
        The experiment file; its ``biology_columns``, or when it names none the
        platemap columns that differ among the control wells, give the kinds.

    Returns
    -------
    dict of (str, str) to str
        The kind of each well keyed on platemap name and canonical well name,
        such as ``cell_type=failing``; empty when there is no biology column.
    """
    platemaps, experiment = _read_experiment(experiment_file)
    return _biology(experiment_file, platemaps, experiment)[3]


def experiment_from_file(experiment_file: ExperimentFile) -> Experiment:
    """Build the experiment that an experiment file describes.

    Parameters
    ----------
    experiment_file : cytodxrx.experiment_file.ExperimentFile
        The experiment file, as read by
        `cytodxrx.experiment_file.read_experiment_file`.

    Returns
    -------
    cytodxrx.experiment.Experiment
        The plate format and the design table.
    """
    return _read_experiment(experiment_file)[1]


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Turn a table into JSON-ready records."""
    return json.loads(table.to_json(orient="records"))


def check_design_minimums(design: pd.DataFrame) -> dict[str, Any]:
    """Compare a design's control wells with the minimums of the design study.

    Parameters
    ----------
    design : pandas.DataFrame
        The experiment design, as `cytodxrx.design.build_experiment_design`
        builds it.

    Returns
    -------
    dict
        ``interior_controls``: for each plate layout, its control wells in
        columns that hold compounds, and whether they are below
        `cytodxrx.decision_rules.MIN_INTERIOR_CONTROLS_PER_LAYOUT`;
        ``control_wells``: for each plate, its control wells, and whether they
        are below `cytodxrx.decision_rules.MIN_CONTROL_WELLS_FOR_CELL_COUNT`;
        and the two minimums.
    """
    layouts = find_plate_layouts(design).set_index(PLATE)["Metadata_Plate_Layout"]
    in_use = design[design["Metadata_Role"] != "empty"]
    controls = in_use[in_use["Metadata_Role"] == "control"]
    first_plates = layouts.reset_index().drop_duplicates("Metadata_Plate_Layout")
    per_layout = []
    for _, row in first_plates.iterrows():
        plate_wells = in_use[in_use[PLATE] == row[PLATE]]
        compound_columns = set(
            plate_wells.loc[
                plate_wells["Metadata_Role"] == "compound", "Metadata_Column"
            ]
        )
        plate_controls = plate_wells[plate_wells["Metadata_Role"] == "control"]
        interior_count = int(
            plate_controls["Metadata_Column"].isin(compound_columns).sum()
        )
        per_layout.append(
            {
                "plate_layout": int(row["Metadata_Plate_Layout"]),
                "interior_controls": interior_count,
                "below_minimum": interior_count < MIN_INTERIOR_CONTROLS_PER_LAYOUT,
            }
        )
    per_plate = controls.groupby(PLATE).size().reindex(layouts.index, fill_value=0)
    return {
        "min_interior_controls_per_layout": MIN_INTERIOR_CONTROLS_PER_LAYOUT,
        "min_control_wells_for_cell_count": MIN_CONTROL_WELLS_FOR_CELL_COUNT,
        "interior_controls": per_layout,
        "control_wells": [
            {
                "plate": str(plate),
                "control_wells": int(count),
                "below_minimum": bool(count < MIN_CONTROL_WELLS_FOR_CELL_COUNT),
            }
            for plate, count in per_plate.items()
        ],
    }


def inspect_experiment(experiment_file: ExperimentFile) -> dict[str, Any]:
    """Inspect the plate design of an experiment.

    Parameters
    ----------
    experiment_file : cytodxrx.experiment_file.ExperimentFile
        The experiment file, as read by
        `cytodxrx.experiment_file.read_experiment_file`.

    Returns
    -------
    dict
        A summary that `json.dumps` can write, with the keys:

        - ``cytodxrx_version`` and ``significance_level``.
        - ``experiment``: the plate format and the numbers of plates, platemaps
          and plate layouts.
        - ``replicates``: how many compounds sit at one well position, and at
          more than one.
        - ``identifiability``: for each position effect, its weakest grade over
          the plate layouts and what that grade assumes.
        - ``limitations``: the control wells that differ in a platemap column
          (those columns, ``biology_columns``, divide the wells into kinds, and
          the grades compare only wells of one kind), the plate layouts whose
          compounds follow their identifier order, the label test if the
          experiment file names a label column, and the design minimums
          (`check_design_minimums`).
    """
    columns = experiment_file.platemap_columns
    platemaps, experiment = _read_experiment(experiment_file)
    design = experiment.design
    plate_layouts = find_plate_layouts(design)
    replicate_counts = count_compound_replicates(design)
    control_differences, biology_columns, biology_source, kinds = _biology(
        experiment_file, platemaps, experiment
    )
    grades = grade_position_effect_identifiability(experiment, kinds)
    weakest = weakest_grade_by_artifact(grades)
    assumption_of = grades.drop_duplicates(
        ["Metadata_Technical_Artifact", "Metadata_Identifiability"]
    ).set_index(["Metadata_Technical_Artifact", "Metadata_Identifiability"])[
        "Metadata_Assumption"
    ]
    identifier_order = check_identifier_order_against_position(
        design, experiment.plate_format
    )
    n_order_tests = max(1, 2 * len(identifier_order))
    order_level = SIGNIFICANCE_LEVEL / n_order_tests
    identifier_order["follows_identifier_order"] = (
        identifier_order[["p_row_by_row", "p_column_by_column"]].min(axis=1)
        <= order_level
    )
    limitations: dict[str, Any] = {
        "control_well_differences": _records(control_differences),
        "biology_columns": biology_columns,
        "biology_columns_source": biology_source,
        "identifier_order": {
            "level_per_test": order_level,
            "plate_layouts": _records(identifier_order),
        },
        "design_minimums": check_design_minimums(design),
    }
    if experiment_file.label_column is not None:
        labels = labels_from_platemaps(
            platemaps, columns.compound, experiment_file.label_column
        )
        label_test = check_labels_against_position(design, labels)
        label_test["follows_position"] = label_test["p_value"] <= SIGNIFICANCE_LEVEL / 2
        limitations["labels"] = {
            "label_column": experiment_file.label_column,
            "level_per_test": SIGNIFICANCE_LEVEL / 2,
            "tests": _records(label_test),
        }
    positions = replicate_counts["Metadata_Well_Position_Count"]
    return {
        "cytodxrx_version": __version__,
        "significance_level": SIGNIFICANCE_LEVEL,
        "experiment": {
            "plate_format": [
                experiment.plate_format.n_rows,
                experiment.plate_format.n_columns,
            ],
            "plates": int(design[PLATE].nunique()),
            "platemaps": int(design["Metadata_Platemap"].nunique()),
            "plate_layouts": int(plate_layouts["Metadata_Plate_Layout"].nunique()),
        },
        "replicates": {
            "compounds": len(replicate_counts),
            "compounds_at_one_well_position": int((positions == 1).sum()),
            "compounds_at_several_well_positions": int((positions > 1).sum()),
        },
        "identifiability": {
            "weakest": [
                {
                    "technical_artifact": artifact,
                    "identifiability": grade.value,
                    "assumption": str(assumption_of.loc[(artifact, grade.value)]),
                }
                for artifact, grade in weakest.items()
            ],
        },
        "limitations": limitations,
    }


def write_inspection(summary: dict[str, Any], path: str | Path) -> None:
    """Write an inspection summary as indented JSON.

    Parameters
    ----------
    summary : dict
        The output of `inspect_experiment`.
    path : str or pathlib.Path
        The JSON file to write.
    """
    Path(path).write_text(json.dumps(summary, indent=2) + "\n")


def describe_inspection(summary: dict[str, Any]) -> str:
    """Describe an inspection summary in a few lines of text.

    Parameters
    ----------
    summary : dict
        The output of `inspect_experiment`.

    Returns
    -------
    str
        The plates and layouts, the weakest grade of each position effect, and the
        number of limitations found.
    """
    experiment = summary["experiment"]
    rows, columns = experiment["plate_format"]
    replicates = summary["replicates"]
    lines = [
        f"{experiment['plates']} plates of {rows} x {columns} wells, "
        f"{experiment['platemaps']} platemaps, "
        f"{experiment['plate_layouts']} plate layouts",
        f"{replicates['compounds']} compounds, "
        f"{replicates['compounds_at_one_well_position']} at one well position",
        "",
        "position effect            grade",
    ]
    lines += [
        f"{entry['technical_artifact']:<26} {entry['identifiability']}"
        for entry in summary["identifiability"]["weakest"]
    ]
    limitations = summary["limitations"]
    differing = {
        entry["platemap_column"] for entry in limitations["control_well_differences"]
    }
    following = [
        entry["Metadata_Plate_Layout"]
        for entry in limitations["identifier_order"]["plate_layouts"]
        if entry["follows_identifier_order"]
    ]
    lines += [
        "",
        "control wells differ in: " + (", ".join(sorted(differing)) or "nothing"),
        "plate layouts in identifier order: "
        + (", ".join(str(layout) for layout in following) or "none"),
    ]
    minimums = limitations["design_minimums"]
    few_interior = [
        str(entry["plate_layout"])
        for entry in minimums["interior_controls"]
        if entry["below_minimum"]
    ]
    few_controls = [
        entry["plate"] for entry in minimums["control_wells"] if entry["below_minimum"]
    ]
    lines += [
        f"plate layouts with fewer than {minimums['min_interior_controls_per_layout']}"
        " controls among the compounds: " + (", ".join(few_interior) or "none"),
        f"plates with fewer than {minimums['min_control_wells_for_cell_count']}"
        f" control wells: {len(few_controls)} of {len(minimums['control_wells'])}",
    ]
    if "labels" in limitations:
        label_summary = limitations["labels"]
        flagged = [
            test["position"]
            for test in label_summary["tests"]
            if test["follows_position"]
        ]
        lines.append(
            f"{label_summary['label_column']} follows: "
            + (", ".join(flagged) or "neither row nor column")
        )
    return "\n".join(lines) + "\n"
