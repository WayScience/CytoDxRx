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
    features: null                     # optional: feature names or globs to include
    exclude_features: []               # optional: feature names or globs to exclude

Unknown keys are an error, so that a typo cannot silently change a run.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from cytodxrx.config_checks import check_keys, load_yaml
from cytodxrx.design import BarcodeColumns, PlatemapColumns
from cytodxrx.exceptions import ExperimentError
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
    "features",
    "exclude_features",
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
    features : tuple of str or None
        Feature names or ``fnmatch`` glob patterns to include in discovery and
        correction; None (default) includes all non-``Metadata_`` feature columns.
    exclude_features : tuple of str
        Feature names or ``fnmatch`` glob patterns to exclude from discovery and
        correction (applied after ``features``); excluded columns pass through
        unchanged in `apply_correction_plan`.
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
    features: tuple[str, ...] | None = None
    exclude_features: tuple[str, ...] = ()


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


def _biology_columns(value: object) -> tuple[str, ...] | None:
    """Return the biology columns; None when the experiment file leaves them out."""
    if value == "unset" or value is None:
        return None
    if not isinstance(value, list):
        msg = f"biology_columns must be a list of platemap columns, got {value!r}"
        raise ExperimentFileError(msg)
    return tuple(str(column) for column in value)


def _cell_count_adjustment(value: object) -> str:
    """Return the cell count mode, which must be one of the three."""
    if value not in CELL_COUNT_ADJUSTMENTS:
        msg = (
            f"cell_count_adjustment must be one of {list(CELL_COUNT_ADJUSTMENTS)}, "
            f"got {value!r}"
        )
        raise ExperimentFileError(msg)
    return str(value)


def _feature_patterns(value: object, name: str) -> tuple[str, ...] | None:
    """Validate an optional list of feature names or glob patterns."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        msg = f"{name} must be a list of non-empty strings, got {value!r}"
        raise ExperimentFileError(msg)
    return tuple(value)


def _matches_feature(feature: str, pattern: str) -> bool:
    """Return whether ``feature`` matches a literal name or ``fnmatch`` glob."""
    return feature == pattern or fnmatchcase(feature, pattern)


def select_features(
    available: Sequence[str],
    include: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
) -> list[str]:
    """Filter profile feature names by optional include and exclude glob patterns.

    Parameters
    ----------
    available : sequence of str
        Candidate feature column names, in profile order.
    include : sequence of str or None, optional
        Feature names or ``fnmatch`` glob patterns to keep; ``None`` keeps every
        feature in ``available``. Every pattern in ``include`` must match at
        least one feature in ``available`` so typos fail fast.
    exclude : sequence of str, optional
        Feature names or ``fnmatch`` glob patterns to drop after ``include`` is
        applied.

    Returns
    -------
    list of str
        The selected feature names, preserving the order of ``available``.

    Raises
    ------
    cytodxrx.exceptions.ExperimentError
        If a pattern in ``include`` matches nothing in ``available`` or if no
        features remain after filtering.
    """
    selected = list(available)
    if include is not None:
        unmatched = [
            pattern
            for pattern in include
            if not any(_matches_feature(feature, pattern) for feature in available)
        ]
        if unmatched:
            msg = f"features pattern(s) matched no profile columns: {unmatched}"
            raise ExperimentError(msg)
        selected = [
            feature
            for feature in selected
            if any(_matches_feature(feature, pattern) for pattern in include)
        ]
    if exclude:
        selected = [
            feature
            for feature in selected
            if not any(_matches_feature(feature, pattern) for pattern in exclude)
        ]
    if not selected:
        msg = (
            "no features remain after applying features / exclude_features "
            "from the experiment file"
        )
        raise ExperimentError(msg)
    return selected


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
        If a key is missing, unknown or repeated, the version is not supported,
        or a value has the wrong type.
    """
    path = Path(path).resolve()
    contents = check_keys(
        load_yaml(
            path.read_text(encoding="utf-8"),
            f"experiment file {path.name}",
            ExperimentFileError,
        ),
        _REQUIRED,
        _OPTIONAL,
        f"experiment file {path.name}",
        ExperimentFileError,
    )
    version = contents["cytodxrx_experiment"]
    if isinstance(version, bool) or version != FORMAT_VERSION:
        msg = (
            f"experiment file version {version!r} is not supported; "
            f"use {FORMAT_VERSION}"
        )
        raise ExperimentFileError(msg)
    base = path.parent
    barcode_spec = check_keys(
        contents["barcode_columns"],
        {"plate", "platemap"},
        set(),
        "barcode_columns",
        ExperimentFileError,
    )
    platemap_spec = check_keys(
        contents["platemap_columns"],
        {"well", "compound"},
        {"solvent", "role", "control_values"},
        "platemap_columns",
        ExperimentFileError,
    )
    format_spec = contents["plate_format"]
    if isinstance(format_spec, list):
        format_spec = tuple(format_spec)
    try:
        format_ = plate_format(format_spec)
    except (TypeError, ValueError) as error:
        msg = f"plate_format: {error}"
        raise ExperimentFileError(msg) from None
    for path_key in ("barcode_file", "platemap_dir"):
        if not isinstance(contents[path_key], str) or not contents[path_key]:
            msg = f"{path_key} must be a path"
            raise ExperimentFileError(msg)
    raw_control_values = platemap_spec.get("control_values")
    if raw_control_values is not None and not isinstance(raw_control_values, list):
        msg = "platemap_columns.control_values must be a list of values"
        raise ExperimentFileError(msg)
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
            control_values=tuple(str(value) for value in raw_control_values or ()),
        ),
        label_column=contents.get("label_column"),
        profiles=_profile_paths(contents.get("profiles"), base),
        cell_count_column=contents.get("cell_count_column"),
        biology_columns=_biology_columns(contents.get("biology_columns", "unset")),
        cell_count_adjustment=_cell_count_adjustment(
            contents.get("cell_count_adjustment") or "none"
        ),
        features=_feature_patterns(contents.get("features"), "features"),
        exclude_features=(
            _feature_patterns(contents.get("exclude_features"), "exclude_features")
            or ()
        ),
    )
