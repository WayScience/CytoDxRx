"""Tests for the experiment file and the inspect step, on the SK-N-AS fixture."""

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

import cytodxrx.inspect_design as inspect_mod
from cytodxrx.cli import main
from cytodxrx.decision_rules import SIGNIFICANCE_LEVEL
from cytodxrx.experiment_file import ExperimentFileError, read_experiment_file
from cytodxrx.inspect_design import check_design_minimums, inspect_experiment
from cytodxrx.plate import PlateFormat
from cytodxrx.simulation import simulate_experiment

DATA = Path(__file__).parent / "data"

SKNAS_FILE = """\
cytodxrx_experiment: 1
plate_format: 384
barcode_file: {data}/sknas/barcode_platemap.csv
platemap_dir: {data}/sknas
barcode_columns: {{plate: Plate_Barcode, platemap: File_Name}}
platemap_columns: {{well: Well_Position, compound: Batch_Id, solvent: Solvent}}
"""

CARDIAC_FILE = """\
cytodxrx_experiment: 1
plate_format: [8, 12]
barcode_file: {data}/cardiac/barcode_platemap.csv
platemap_dir: {data}/cardiac
barcode_columns: {{plate: plate_barcode, platemap: platemap_file}}
platemap_columns:
  well: well_position
  compound: treatment
  control_values: [DMSO]
label_column: Pathway
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(text.format(data=DATA))
    return path


def test_the_experiment_file_is_read(tmp_path: Path) -> None:
    experiment_file = read_experiment_file(_write(tmp_path, CARDIAC_FILE))
    assert (
        experiment_file.plate_format.n_rows,
        experiment_file.plate_format.n_columns,
    ) == (8, 12)
    assert experiment_file.platemap_columns.control_values == ("DMSO",)
    assert experiment_file.platemap_columns.solvent is None
    assert experiment_file.label_column == "Pathway"
    assert experiment_file.profiles == ()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda text: text + "colour: red\n", "unknown keys"),
        (lambda text: text.replace("plate_format: 384\n", ""), "missing"),
        (
            lambda text: text.replace(
                "cytodxrx_experiment: 1", "cytodxrx_experiment: 2"
            ),
            "not supported",
        ),
        (
            lambda text: text.replace("plate_format: 384", "plate_format: 100"),
            "plate_format",
        ),
        (
            lambda text: text.replace("solvent: Solvent", "solvent: Solvent, dose: x"),
            "unknown keys",
        ),
    ],
    ids=["unknown key", "missing key", "version", "format", "unknown column key"],
)
def test_a_wrong_experiment_file_is_an_error(
    tmp_path: Path, change: Callable[[str], str], message: str
) -> None:
    with pytest.raises(ExperimentFileError, match=message):
        read_experiment_file(_write(tmp_path, change(SKNAS_FILE)))


def test_inspect_sknas(tmp_path: Path) -> None:
    # One SK-N-AS plate (BR00148919): DMSO-only wells in columns 2 and 24 (read from
    # the platemap), compounds in columns 3 to 22, columns 1 and 23 empty.
    summary = inspect_experiment(read_experiment_file(_write(tmp_path, SKNAS_FILE)))
    assert summary["experiment"] == {
        "plate_format": [16, 24],
        "plates": 1,
        "platemaps": 1,
        "plate_layouts": 1,
    }
    grades = {
        entry["technical_artifact"]: entry["identifiability"]
        for entry in summary["identifiability"]["weakest"]
    }
    assert grades["control_column_offset"] == "by_design"
    # one plate layout: each compound sits at one position, so comparisons that
    # need the compounds are confounded with them
    assert grades["control_interior_offset"] == "not_identifiable"
    assert grades["row_effect"] == "by_design"
    assert grades["tilt"] == "not_identifiable"
    assert summary["limitations"]["control_well_differences"] == []
    json.dumps(summary)


def test_inspect_cardiac_reports_its_limitations(tmp_path: Path) -> None:
    summary = inspect_experiment(read_experiment_file(_write(tmp_path, CARDIAC_FILE)))
    differing = {
        entry["platemap_column"]
        for entry in summary["limitations"]["control_well_differences"]
    }
    assert differing == {"cell_type", "heart_number", "heart_failure_type"}
    assert summary["limitations"]["labels"]["label_column"] == "Pathway"
    assert [test["position"] for test in summary["limitations"]["labels"]["tests"]] == [
        "row",
        "column",
    ]


def test_the_command_line_writes_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiment = _write(tmp_path, CARDIAC_FILE)
    output = tmp_path / "out.json"
    assert main(["inspect", str(experiment), "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert (
        "control wells differ in: cell_type, heart_failure_type, heart_number"
        in printed
    )
    assert json.loads(output.read_text())["experiment"]["plates"] == 2


def test_biology_columns_named_in_the_experiment_file(tmp_path: Path) -> None:
    named = CARDIAC_FILE + "biology_columns: [cell_type]\n"
    summary = inspect_experiment(read_experiment_file(_write(tmp_path, named)))
    limitations = summary["limitations"]
    assert limitations["biology_columns"] == ["cell_type"]
    assert limitations["biology_columns_source"] == "named in the experiment file"
    inferred = inspect_experiment(read_experiment_file(_write(tmp_path, CARDIAC_FILE)))
    assert inferred["limitations"]["biology_columns"] == [
        "cell_type",
        "heart_failure_type",
        "heart_number",
    ]
    assert inferred["limitations"]["biology_columns_source"].startswith("inferred")
    none = inspect_experiment(
        read_experiment_file(_write(tmp_path, CARDIAC_FILE + "biology_columns: []\n"))
    )
    assert none["limitations"]["biology_columns"] == []


def test_an_unknown_biology_column_is_an_error(tmp_path: Path) -> None:
    text = CARDIAC_FILE + "biology_columns: [genotype]\n"
    with pytest.raises(ValueError, match="not columns of any platemap"):
        inspect_experiment(read_experiment_file(_write(tmp_path, text)))


@pytest.mark.parametrize(
    ("options", "few_interior", "few_controls"),
    [
        ({"interior_controls": 16}, False, False),
        ({"interior_controls": 4}, True, True),
        ({"interior_controls": 16, "control_columns": ()}, False, True),
    ],
    ids=["the study's base design", "4 interior controls", "no control columns"],
)
def test_designs_below_the_study_minimums_are_flagged(
    options: dict, few_interior: bool, few_controls: bool
) -> None:
    # On 384-well plates with two control columns of 16 DMSO wells: 16 among
    # the compounds of each layout meet both minimums (48 control wells per
    # plate); 4 meet neither (36 control wells); 16 without control columns
    # meet the interior one only.
    design = simulate_experiment(PlateFormat(16, 24), **options).design
    minimums = check_design_minimums(design)
    assert {e["below_minimum"] for e in minimums["interior_controls"]} == {few_interior}
    assert {e["below_minimum"] for e in minimums["control_wells"]} == {few_controls}


def test_experiment_file_rejects_scalar_control_values_and_bool_version(
    tmp_path: Path,
) -> None:
    bad_controls = CARDIAC_FILE.replace(
        "control_values: [DMSO]", "control_values: DMSO"
    )
    with pytest.raises(ExperimentFileError, match="must be a list"):
        read_experiment_file(_write(tmp_path, bad_controls))
    bad_version = CARDIAC_FILE.replace(
        "cytodxrx_experiment: 1", "cytodxrx_experiment: true"
    )
    with pytest.raises(ExperimentFileError, match="version"):
        read_experiment_file(_write(tmp_path, bad_version))


def test_design_minimums_counts_interior_controls_per_layout() -> None:
    # Layout 0 has controls in column 1 and compounds in columns 2-3 (0 interior
    # controls); layout 1 has compounds in column 1 and controls in columns 2-3.
    # Evaluating compound columns globally would miscount layout 0's column-1
    # controls as interior.
    design = simulate_experiment(
        PlateFormat(4, 6), n_layouts=2, plates_per_layout=1
    ).design
    plate0, _plate1 = list(dict.fromkeys(design["Metadata_Plate"]))
    design = design.copy()
    is_p0 = design["Metadata_Plate"] == plate0
    design.loc[is_p0 & (design["Metadata_Column"] == 1), "Metadata_Role"] = "control"
    design.loc[is_p0 & (design["Metadata_Column"] != 1), "Metadata_Role"] = "compound"
    design.loc[~is_p0 & (design["Metadata_Column"] == 1), "Metadata_Role"] = "compound"
    design.loc[~is_p0 & (design["Metadata_Column"] != 1), "Metadata_Role"] = "control"
    minimums = check_design_minimums(design)
    assert [e["interior_controls"] for e in minimums["interior_controls"]] == [0, 0]


def test_inspection_thresholds_are_inclusive_at_equality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp_file = read_experiment_file(_write(tmp_path, CARDIAC_FILE))
    order_level = SIGNIFICANCE_LEVEL / 2  # 1 layout -> 2 tests
    label_level = SIGNIFICANCE_LEVEL / 2

    def fake_order(design: object, plate_format: object) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Metadata_Plate_Layout": 0,
                    "p_row_by_row": order_level,
                    "p_column_by_column": 1.0,
                }
            ]
        )

    def fake_labels(design: object, labels: object) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"axis": "row", "p_value": label_level},
                {"axis": "column", "p_value": label_level + 1e-4},
            ]
        )

    monkeypatch.setattr(
        inspect_mod, "check_identifier_order_against_position", fake_order
    )
    monkeypatch.setattr(inspect_mod, "check_labels_against_position", fake_labels)
    summary = inspect_experiment(exp_file)
    assert summary["limitations"]["identifier_order"]["plate_layouts"][0][
        "follows_identifier_order"
    ]
    label_tests = summary["limitations"]["labels"]["tests"]
    assert label_tests[0]["follows_position"] is True
    assert label_tests[1]["follows_position"] is False
