"""Simulated experiments with planted technical artifacts, for validation.

`simulate_experiment` builds a design like the neuroblastoma screens on a smaller
plate: controls in the second and second-to-last columns, compounds in the
columns between them, the outer columns empty, and each plate layout holding its
own compounds at random positions.
`simulate_profiles` draws well-level profiles for it, in original units, and
plants the artifacts it is asked to, with known sizes.
A correction is validated when its detector finds a planted artifact, does not
find an absent one, and its fit recovers what was planted.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cytodxrx.design import (
    COLUMN,
    PLATE,
    ROLE,
    ROW,
    WELL,
    BarcodeColumns,
    PlatemapColumns,
    Role,
    build_experiment_design,
)
from cytodxrx.experiment import Experiment
from cytodxrx.plate import PlateFormat, row_index
from cytodxrx.plate_layout import find_plate_layouts

INTERIOR_PLACEMENTS = ("scattered", "column", "edge_rows")
"""Where the DMSO wells among the compounds go: at random, filling the middle
compound column (and the next ones), or along the top and bottom rows."""


def _interior_control_wells(
    plate_format: PlateFormat,
    compound_columns: list[int],
    n_controls: int,
    placement: str,
) -> set[str]:
    """Return the wells of a fixed placement of the DMSO wells among compounds."""
    if placement == "column":
        middle = len(compound_columns) // 2
        ordered = compound_columns[middle:] + compound_columns[:middle][::-1]
        cells = [
            (row, column) for column in ordered for row in range(plate_format.n_rows)
        ]
    else:  # edge_rows: alternate the top and bottom rows, then the next ones in
        rows = []
        for depth in range(plate_format.n_rows // 2):
            rows += [depth, plate_format.n_rows - 1 - depth]
        cells = [(row, column) for row in rows for column in compound_columns]
    return {plate_format.name(row, column - 1) for row, column in cells[:n_controls]}


def simulated_platemaps(  # noqa: PLR0913 - the plate and the placement of its wells
    plate_format: PlateFormat | None = None,
    n_layouts: int = 4,
    plates_per_layout: int = 2,
    seed: int = 0,
    interior_controls: int = 0,
    *,
    control_columns: tuple[int, ...] | None = None,
    interior_placement: str = "scattered",
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build the barcode table and platemaps of a simulated experiment.

    Parameters
    ----------
    plate_format : cytodxrx.plate.PlateFormat, optional
        The plate size; by default 8 x 12 (96 wells).
    n_layouts : int, optional
        The number of plate layouts; each holds its own compounds.
    plates_per_layout : int, optional
        The number of replicate plates of each layout.
    seed : int, optional
        The seed of the random placement.
    interior_controls : int, optional
        The number of wells among the compounds of each layout that hold DMSO
        instead of a compound. These shared controls are what lets the
        control-to-interior offset be estimated by design.
    control_columns : tuple of int, optional
        The 1-based columns that hold only DMSO; by default 2 and
        ``n_columns - 1``. Empty for a plate whose only controls sit among the
        compounds.
    interior_placement : str, optional
        Where the DMSO wells among the compounds go, one of
        `INTERIOR_PLACEMENTS`: ``scattered`` (default) at random positions in
        each layout, ``column`` filling the middle compound column, the same in
        every layout, or ``edge_rows`` along the top and bottom rows.

    Returns
    -------
    tuple of pandas.DataFrame and dict of str to pandas.DataFrame
        The barcode table (columns ``plate`` and ``map``) and the platemaps
        (columns ``well``, ``compound`` and ``solvent``), with controls (DMSO) in
        the control columns, one compound per well in the other columns between
        the first and the last, and columns 1 and ``n_columns`` empty.

    Raises
    ------
    ValueError
        For another placement.
    """
    if interior_placement not in INTERIOR_PLACEMENTS:
        msg = f"interior_placement must be one of {INTERIOR_PLACEMENTS}"
        raise ValueError(msg)
    plate_format = plate_format or PlateFormat(8, 12)
    rng = np.random.default_rng(seed)
    n_columns = plate_format.n_columns
    if control_columns is None:
        control_columns = (2, n_columns - 1)
    compound_columns = [
        column for column in range(2, n_columns) if column not in control_columns
    ]
    interior = [
        plate_format.name(row, column - 1)
        for row in range(plate_format.n_rows)
        for column in compound_columns
    ]
    fixed = (
        _interior_control_wells(
            plate_format, compound_columns, interior_controls, interior_placement
        )
        if interior_placement != "scattered"
        else set()
    )
    platemaps = {}
    barcode_rows = []
    for layout in range(n_layouts):
        compounds = [
            f"C{layout:02d}-{k:04d}" for k in range(len(interior) - interior_controls)
        ]
        if fixed:
            shuffled = iter(rng.permutation(compounds))
            placed: list[str | None] = [
                None if well in fixed else next(shuffled) for well in interior
            ]
        else:
            placed = rng.permutation(compounds + [None] * interior_controls).tolist()
        wells = interior + [
            plate_format.name(row, column - 1)
            for row in range(plate_format.n_rows)
            for column in control_columns
        ]
        platemaps[f"layout_{layout}"] = pd.DataFrame(
            {
                "well": wells,
                "compound": list(placed) + [None] * (len(wells) - len(interior)),
                "solvent": "DMSO",
            }
        )
        barcode_rows += [
            {"plate": f"P{layout}{plate}", "map": f"layout_{layout}"}
            for plate in range(plates_per_layout)
        ]
    return pd.DataFrame(barcode_rows), platemaps


def simulate_experiment(  # noqa: PLR0913 - the options of `simulated_platemaps`
    plate_format: PlateFormat | None = None,
    n_layouts: int = 4,
    plates_per_layout: int = 2,
    seed: int = 0,
    interior_controls: int = 0,
    *,
    control_columns: tuple[int, ...] | None = None,
    interior_placement: str = "scattered",
) -> Experiment:
    """Build a design with control columns, compound columns and empty edges.

    Parameters
    ----------
    plate_format : cytodxrx.plate.PlateFormat, optional
        The plate size; by default 8 x 12 (96 wells).
    n_layouts : int, optional
        The number of plate layouts; each holds its own compounds.
    plates_per_layout : int, optional
        The number of replicate plates of each layout.
    seed : int, optional
        The seed of the random placement.
    interior_controls : int, optional
        The number of DMSO wells among the compounds of each layout.
    control_columns : tuple of int, optional
        The columns that hold only DMSO; see `simulated_platemaps`.
    interior_placement : str, optional
        Where the DMSO wells among the compounds go; see `simulated_platemaps`.

    Returns
    -------
    cytodxrx.experiment.Experiment
        The design of `simulated_platemaps`.
    """
    plate_format = plate_format or PlateFormat(8, 12)
    barcodes, platemaps = simulated_platemaps(
        plate_format,
        n_layouts,
        plates_per_layout,
        seed,
        interior_controls,
        control_columns=control_columns,
        interior_placement=interior_placement,
    )
    design = build_experiment_design(
        barcodes,
        platemaps,
        plate_format,
        BarcodeColumns("plate", "map"),
        PlatemapColumns("well", "compound", solvent="solvent"),
    )
    return Experiment(plate_format=plate_format, design=design)


@dataclass(frozen=True)
class PlantedArtifacts:
    """The size of each planted artifact; 0 plants nothing.

    Attributes
    ----------
    tilt : float
        The standard deviation of the row and column levels of the map, in units
        of the well noise. Each layout gets an amplitude between 0.7 and 1.3.
    control_column_offset : float
        The standard deviation of a plate-specific offset of the second control
        column.
    control_interior_offset : float
        The standard deviation of an offset shared by all wells outside the
        compound columns.
    cell_count : float
        The standard deviation of the slope of each feature on the log count.
    """

    tilt: float = 0.0
    control_column_offset: float = 0.0
    control_interior_offset: float = 0.0
    cell_count: float = 0.0


@dataclass
class SimulatedProfiles:
    """Simulated profiles and what was planted in them.

    Attributes
    ----------
    profiles : pandas.DataFrame
        Well-level profiles with ``Metadata_Plate``, ``Metadata_Well``,
        ``Metadata_Cell_Count`` and the features ``f00``, ``f01``, ...
    features : list of str
        The feature names.
    truth : dict of str to numpy.ndarray
        The planted map (``row_level``, ``column_level``), layout amplitudes
        (``amplitude`` by layout number), cell-count slopes (``slope``) and plate
        scales (``plate_scale``, plates by features); and, wells by features in
        the rows of ``profiles`` and in plate-scaled units, the effect of each
        well's compound (``compound_effect``, 0 for inactive compounds and
        controls) and the sum of the planted artifacts (``artifact``).
    """

    profiles: pd.DataFrame
    features: list[str]
    truth: dict[str, np.ndarray] = field(default_factory=dict)


def simulate_profiles(  # noqa: PLR0913, PLR0915 - keyword-only options of the draws
    experiment: Experiment,
    planted: PlantedArtifacts | None = None,
    n_features: int = 30,
    seed: int = 0,
    *,
    active_fraction: float = 0.2,
    effect_size: float = 2.0,
    effect_mean: float = 0.0,
    compound_noise: float = 1.0,
    noise_growth: float = 0.0,
    log_count_sd: float = 0.25,
    plate_scale_sd: float | None = None,
    drift: float = 0.0,
) -> SimulatedProfiles:
    """Draw well-level profiles and plant technical artifacts.

    Every feature of a well is, in plate-scaled units, noise with standard
    deviation 1, plus the effect of its compound (by default a fifth of the
    compounds are active, with effects of standard deviation 2), plus the planted
    artifacts.
    Each plate then gets its own center and scale, so the values are in original
    units.

    Parameters
    ----------
    experiment : cytodxrx.experiment.Experiment
        The design, such as from `simulate_experiment`.
    planted : PlantedArtifacts, optional
        The artifacts to plant; by default none.
    n_features : int, optional
        The number of features.
    seed : int, optional
        The seed of the random draws.
    active_fraction : float, optional
        The chance that a compound is active (the hit rate).
    effect_size : float, optional
        The standard deviation of an active compound's effect on each feature.
    effect_mean : float, optional
        The mean of an active compound's effect on each feature; above 0, the
        hits share a direction, as inhibitors in a screen do.
    compound_noise : float, optional
        The standard deviation of the noise of compound wells, in units of the
        noise of control wells.
    noise_growth : float, optional
        How the noise of a compound well grows with its compound's effect: its
        variance is multiplied by ``1 + noise_growth * effect**2``, feature by
        feature.
    log_count_sd : float, optional
        The standard deviation of the natural log of the wells' cell counts.
    plate_scale_sd : float, optional
        The standard deviation of the natural log of each plate's scale; by
        default the scales are uniform between 0.5 and 2.
    drift : float, optional
        The standard deviation of a linear trend of each plate and feature along
        the order in which the wells are imaged (row by row, turning at the end
        of each row), from one end of the plate to the other, in units of the
        well noise. It is not one of the corrected artifacts: it is left in
        ``artifact`` to show what the corrections do with it.

    Notes
    -----
    The random draws do not depend on the artifact sizes or on the noise
    options, so the same seed gives the same noise and compound effects with or
    without artifacts; the drift is drawn from a generator of its own.

    Returns
    -------
    SimulatedProfiles
        The profiles of every compound and control well, and the truth.
    """
    planted = planted or PlantedArtifacts()
    rng = np.random.default_rng(seed)
    design = experiment.design
    wells = design[design[ROLE] != Role.EMPTY.value].reset_index(drop=True)
    n_wells = len(wells)
    fmt = experiment.plate_format
    rows = np.array([row_index(label) for label in wells[ROW]])
    columns = wells[COLUMN].to_numpy() - 1
    plates = wells[PLATE].to_numpy()
    layouts = (
        wells[PLATE]
        .map(find_plate_layouts(design).set_index(PLATE).squeeze("columns"))
        .to_numpy()
    )

    values = rng.normal(size=(n_wells, n_features))
    compound_effect = np.zeros((n_wells, n_features))
    # only compound wells get an effect: a control listed by name (such as DMSO)
    # stays at 0, like a control without one
    compounds = wells["Metadata_Compound"].fillna("").to_numpy(dtype=object, copy=True)
    compounds[(wells[ROLE] != Role.COMPOUND.value).to_numpy()] = ""
    for compound in pd.unique(compounds[compounds != ""]):
        if rng.random() < active_fraction:
            compound_effect[compounds == compound] = rng.normal(
                effect_mean, effect_size, size=n_features
            )
    is_compound_well = (wells[ROLE] == Role.COMPOUND.value).to_numpy()
    noise_scale = np.ones((n_wells, n_features))
    noise_scale[is_compound_well] = compound_noise * np.sqrt(
        1 + noise_growth * compound_effect[is_compound_well] ** 2
    )
    values = values * noise_scale + compound_effect
    clean = values.copy()

    row_level = rng.normal(scale=planted.tilt, size=(fmt.n_rows, n_features))
    column_level = rng.normal(scale=planted.tilt, size=(fmt.n_columns, n_features))
    unique_layouts = list(dict.fromkeys(layouts))
    amplitude = dict(
        zip(unique_layouts, rng.uniform(0.7, 1.3, len(unique_layouts)), strict=True)
    )
    tilt = np.array([amplitude[layout] for layout in layouts])[:, None] * (
        row_level[rows] + column_level[columns]
    )
    values += tilt

    is_control = (wells[ROLE] == Role.CONTROL.value).to_numpy()
    is_compound = (wells[ROLE] == Role.COMPOUND.value).to_numpy()
    # the offset goes to the last column that holds only controls; a design
    # without one has none to offset
    control_only = sorted(set(columns[is_control]) - set(columns[is_compound]))
    for plate in pd.unique(plates):
        offset = rng.normal(scale=planted.control_column_offset, size=n_features)
        if control_only:
            in_column = (plates == plate) & is_control & (columns == control_only[-1])
            values[in_column] += offset
    # the outer wells: in use (every well here is) and in a column that holds no
    # compound well, as `cytodxrx.corrections.control_columns` picks them; by
    # role and position, not by name, so a control listed as DMSO is outer too
    outer = ~np.isin(columns, sorted(set(columns[is_compound])))
    values[outer] += rng.normal(scale=planted.control_interior_offset, size=n_features)

    log_count = rng.normal(np.log(500), log_count_sd, size=n_wells)
    slope = rng.normal(scale=planted.cell_count, size=n_features)
    values += np.outer(log_count - log_count.mean(), slope)

    unique_plates = list(pd.unique(plates))
    plate_center = rng.normal(scale=5.0, size=(len(unique_plates), n_features))
    plate_scale = (
        rng.uniform(0.5, 2.0, size=(len(unique_plates), n_features))
        if plate_scale_sd is None
        else np.exp(
            rng.normal(scale=plate_scale_sd, size=(len(unique_plates), n_features))
        )
    )
    plate_index = np.array([unique_plates.index(plate) for plate in plates])
    if drift:
        values += _drift(rows, columns, plate_index, fmt, drift, n_features, seed)
    artifact = values - clean
    values = values * plate_scale[plate_index] + plate_center[plate_index]

    features = [f"f{k:02d}" for k in range(n_features)]
    profiles = pd.DataFrame(values, columns=features)
    profiles.insert(0, "Metadata_Cell_Count", np.round(np.exp(log_count)))
    profiles.insert(0, WELL, wells[WELL].to_numpy())
    profiles.insert(0, PLATE, plates)
    return SimulatedProfiles(
        profiles,
        features,
        {
            "row_level": row_level,
            "column_level": column_level,
            "amplitude": np.array([amplitude[layout] for layout in unique_layouts]),
            "slope": slope,
            "plate_scale": plate_scale,
            "compound_effect": compound_effect,
            "artifact": artifact,
        },
    )


def imaging_order(rows: np.ndarray, columns: np.ndarray, n_columns: int) -> np.ndarray:
    """Return where each well comes in a row-by-row, turning imaging order.

    Parameters
    ----------
    rows, columns : numpy.ndarray
        The 0-based row and column of each well.
    n_columns : int
        The number of columns of the plate.

    Returns
    -------
    numpy.ndarray
        0 for the first well imaged, ``n_rows * n_columns - 1`` for the last:
        even rows left to right, odd rows right to left.
    """
    along = np.where(rows % 2 == 0, columns, n_columns - 1 - columns)
    return rows * n_columns + along


def _drift(  # noqa: PLR0913, PLR0917 - the positions and the size of the drift
    rows: np.ndarray,
    columns: np.ndarray,
    plate_index: np.ndarray,
    fmt: PlateFormat,
    size: float,
    n_features: int,
    seed: int,
) -> np.ndarray:
    """Draw a linear trend along the imaging order of each plate and feature."""
    rng = np.random.default_rng([seed, 1])
    order = imaging_order(rows, columns, fmt.n_columns) / (fmt.n_wells - 1) - 0.5
    slopes = rng.normal(scale=size, size=(plate_index.max() + 1, n_features))
    return order[:, None] * slopes[plate_index]


def write_simulated_experiment(
    directory: str | Path,
    planted: "PlantedArtifacts | None" = None,
    seed: int = 0,
) -> Path:
    """Write a simulated experiment to files, ready for discover.

    Parameters
    ----------
    directory : str or pathlib.Path
        The folder to write into; it is created if needed.
    planted : PlantedArtifacts, optional
        The artifacts to plant; by default none.
    seed : int, optional
        The seed of the profiles.

    Returns
    -------
    pathlib.Path
        The experiment file. Next to it are ``barcode_platemap.csv``, the
        platemaps in ``platemaps/`` and the profiles in ``profiles.parquet``.
    """
    directory = Path(directory)
    (directory / "platemaps").mkdir(parents=True, exist_ok=True)
    barcodes, platemaps = simulated_platemaps()
    barcodes.to_csv(directory / "barcode_platemap.csv", index=False)
    for name, platemap in platemaps.items():
        platemap.to_csv(directory / "platemaps" / f"{name}.csv", index=False)
    simulated = simulate_profiles(simulate_experiment(), planted, seed=seed)
    simulated.profiles.to_parquet(directory / "profiles.parquet", index=False)
    path = directory / "experiment.yaml"
    path.write_text(
        "cytodxrx_experiment: 1\n"
        "plate_format: [8, 12]\n"
        "barcode_file: barcode_platemap.csv\n"
        "platemap_dir: platemaps\n"
        "barcode_columns: {plate: plate, platemap: map}\n"
        "platemap_columns: {well: well, compound: compound, solvent: solvent}\n"
        "profiles: profiles.parquet\n"
        "cell_count_column: Metadata_Cell_Count\n"
    )
    return path
