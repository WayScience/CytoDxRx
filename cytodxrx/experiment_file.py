"""The experiment file: where the inputs of an experiment are and how to read them.

An experiment file is a small YAML file::

    cytodxrx_experiment: 1
    plate_format: 384                  # or [16, 24]
    barcode_file: barcode_platemap.csv # paths are relative to this file
    platemap_dir: platemaps
    barcode_columns:
      plate: Plate_Barcode
      platemap: File_Name
    platemap_columns:
      well: Well_Position
      compound: Batch_Id
      solvent: Solvent                 # optional
      role: null                       # optional
      control_values: []               # optional, such as [DMSO]
    label_column: null                 # optional, a platemap column such as Pathway
    profiles: profiles/*.parquet       # optional until discover: a file or a glob
    cell_count_column: null            # optional, a column of the profiles
    cell_count_adjustment: none        # optional: none (default), technical, observed
    biology_columns: [cell_type]       # optional, platemap columns that are biology

Unknown keys are an error, so that a typo cannot silently change a run.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from cytodxrx.design import BarcodeColumns, PlatemapColumns
from cytodxrx.plate import PlateFormat, plate_format

FORMAT_VERSION = 1

_REQUIRED = {
    "cytodxrx_experiment",
    "plate_format",
    "barcode_file",
    "platemap_dir",
    "barcode_columns",
    "platemap_columns",
}
_OPTIONAL = {
    "label_column",
    "profiles",
    "cell_count_column",
    "cell_count_adjustment",
    "biology_columns",
}
CELL_COUNT_ADJUSTMENTS = ("none", "technical", "observed")


class ExperimentFileError(ValueError):
    """An experiment file is missing a key, has an unknown one, or a wrong value."""


@dataclass(frozen=True)
class ExperimentFile:
    """The contents of an experiment file, with paths made absolute.

    Attributes
    ----------
    path : pathlib.Path
        The experiment file itself.
    plate_format : cytodxrx.plate.PlateFormat
        The format of every plate.
    barcode_file : pathlib.Path
        The barcode-to-platemap table.
    platemap_dir : pathlib.Path
        The folder of the platemap files.
    barcode_columns : cytodxrx.design.BarcodeColumns
        The column names of the barcode table.
    platemap_columns : cytodxrx.design.PlatemapColumns
        The column names of the platemaps.
    label_column : str or None
        A platemap column that labels compounds, such as a pathway.
    profiles : list of pathlib.Path
        The well-level profile files; empty if the file names none.
    cell_count_column : str or None
        A column of the profiles that holds the number of cells in each well.
    cell_count_adjustment : str
        ``none`` (the default: the cell count is tested and reported, not
        adjusted), ``technical`` or ``observed``; see
        `cytodxrx.corrections.cell_count`.
    biology_columns : tuple of str or None
        Platemap columns that hold biology of interest besides the compound, such
        as a cell type; None when the file does not say (inspect then infers them),
        and empty when the analyst states there are none.
    """

    path: Path
    plate_format: PlateFormat
    barcode_file: Path
    platemap_dir: Path
    barcode_columns: BarcodeColumns
    platemap_columns: PlatemapColumns
    label_column: str | None
    profiles: tuple[Path, ...]
    cell_count_column: str | None
    biology_columns: tuple[str, ...] | None = None
    cell_count_adjustment: str = "none"


def _require_mapping(value: object, what: str) -> dict:
    """Return ``value`` if it is a mapping, else raise an ExperimentFileError."""
    if not isinstance(value, dict):
        msg = f"{what} must be a mapping, got {value!r}"
        raise ExperimentFileError(msg)
    return value


def _check_keys(table: dict, required: set[str], optional: set[str], what: str) -> None:
    """Raise an ExperimentFileError for missing or unknown keys."""
    missing = sorted(required - set(table))
    unknown = sorted(set(table) - required - optional)
    if missing:
        msg = f"{what} is missing {missing}"
        raise ExperimentFileError(msg)
    if unknown:
        known = sorted(required | optional)
        msg = f"{what} has unknown keys {unknown}; the keys are {known}"
        raise ExperimentFileError(msg)


def _profile_paths(spec: object, base: Path) -> tuple[Path, ...]:
    """Turn the ``profiles`` entry (a file, a list or globs) into absolute paths."""
    if spec is None:
        return ()
    specs = spec if isinstance(spec, list) else [spec]
    paths: list[Path] = []
    for item in specs:
        pattern = str(item)
        if any(character in pattern for character in "*?["):
            matches = sorted(base.glob(pattern))
            if not matches:
                msg = f"no profile file matches {pattern!r} in {base}"
                raise ExperimentFileError(msg)
            paths.extend(matches)
        else:
            paths.append(base / pattern)
    return tuple(paths)


def read_experiment_file(path: str | Path) -> ExperimentFile:
    """Read and check an experiment file.

    Parameters
    ----------
    path : str or pathlib.Path
        The YAML file; its format is described at the top of this module.

    Returns
    -------
    ExperimentFile
        The contents, with every path made absolute relative to the file.

    Raises
    ------
    ExperimentFileError
        If a key is missing or unknown, the version is not supported, or a value
        has the wrong type.
    """
    path = Path(path).resolve()
    contents = _require_mapping(yaml.safe_load(path.read_text()), str(path))
    _check_keys(contents, _REQUIRED, _OPTIONAL, f"experiment file {path.name}")
    if contents["cytodxrx_experiment"] != FORMAT_VERSION:
        version = contents["cytodxrx_experiment"]
        msg = (
            f"experiment file version {version!r} is not supported; "
            f"use {FORMAT_VERSION}"
        )
        raise ExperimentFileError(msg)
    base = path.parent
    barcode_spec = _require_mapping(contents["barcode_columns"], "barcode_columns")
    _check_keys(barcode_spec, {"plate", "platemap"}, set(), "barcode_columns")
    platemap_spec = _require_mapping(contents["platemap_columns"], "platemap_columns")
    _check_keys(
        platemap_spec,
        {"well", "compound"},
        {"solvent", "role", "control_values"},
        "platemap_columns",
    )
    format_spec = contents["plate_format"]
    if isinstance(format_spec, list):
        format_spec = tuple(format_spec)
    try:
        format_ = plate_format(format_spec)
    except (TypeError, ValueError) as error:
        msg = f"plate_format: {error}"
        raise ExperimentFileError(msg) from None
    return ExperimentFile(
        path=path,
        plate_format=format_,
        barcode_file=base / contents["barcode_file"],
        platemap_dir=base / contents["platemap_dir"],
        barcode_columns=BarcodeColumns(
            str(barcode_spec["plate"]), str(barcode_spec["platemap"])
        ),
        platemap_columns=PlatemapColumns(
            well=str(platemap_spec["well"]),
            compound=str(platemap_spec["compound"]),
            solvent=platemap_spec.get("solvent"),
            role=platemap_spec.get("role"),
            control_values=tuple(
                str(value) for value in platemap_spec.get("control_values") or ()
            ),
        ),
        label_column=contents.get("label_column"),
        profiles=_profile_paths(contents.get("profiles"), base),
        cell_count_column=contents.get("cell_count_column"),
        biology_columns=_biology_columns(contents.get("biology_columns", "unset")),
        cell_count_adjustment=_cell_count_adjustment(
            contents.get("cell_count_adjustment") or "none"
        ),
    )


def _cell_count_adjustment(value: object) -> str:
    """Return the cell count mode, which must be one of the three."""
    if value not in CELL_COUNT_ADJUSTMENTS:
        msg = (
            f"cell_count_adjustment must be one of {list(CELL_COUNT_ADJUSTMENTS)}, "
            f"got {value!r}"
        )
        raise ExperimentFileError(msg)
    return str(value)


def _biology_columns(value: object) -> tuple[str, ...] | None:
    """Return the biology columns; None when the experiment file leaves them out."""
    if value == "unset" or value is None:
        return None
    if not isinstance(value, list):
        msg = f"biology_columns must be a list of platemap columns, got {value!r}"
        raise ExperimentFileError(msg)
    return tuple(str(column) for column in value)
