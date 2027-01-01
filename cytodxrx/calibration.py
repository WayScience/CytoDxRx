"""Fit the simulator's parameters to a real screen.

`fit_simulation_parameters` measures, on a screen's well-level profiles, the
quantities that `cytodxrx.simulation.simulate_profiles` draws: the well noise,
how many features it effectively has, how many compounds are active and how
strong they are, how the noise of compound wells grows with their effect, the
size of each planted artifact, the spread of the cell counts and of the plate
scales. Every size is in units of the noise of the control wells, as in the
simulator: each plate's noise is measured on its control wells within their
plate, column and control, with the cell-count slopes taken out.

The artifact sizes are mean squares less what the noise and the tilt
contribute. The compound effects are fitted against a null of control wells
laid out like the compounds' replicates: the share of compounds above it, and
medians for their size and noise, so that a few extreme compounds do not set
the fit. `tests/test_calibration.py` checks that the fit recovers the
parameters of simulated screens; ``docs/make_calibration.py`` checks it on real
screens by simulating held-out plates from the fit. Two biases remain: the
share of active compounds counts only those strong enough to clear the null,
and the cell-count slopes come out somewhat small.

Not fitted, and chosen in the simulator:

- the mean of the compound effects (hits sharing a direction), which cannot be
  told apart from a plate-wide shift once plates are centered;
- the plate centers, which the plate scaling removes;
- the drift along the imaging order, which the tilt and the control offsets
  absorb in part; it is a stress option of the simulator.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from cytodxrx.correction import CorrectionContext
from cytodxrx.correction_pipeline import CorrectionRun, found, run_corrections
from cytodxrx.correction_registry import CORRECTION_ORDER
from cytodxrx.experiment import Experiment
from cytodxrx.simulation import PlantedArtifacts, SimulatedProfiles, simulate_profiles

MIN_REPLICATES = 2
SIMULATED_COUNT = "Metadata_Cell_Count"
"""The cell-count column of `cytodxrx.simulation.simulate_profiles`."""
COUNT_ITERATIONS = 3
"""How many times the noise and the cell-count slopes are measured in turn."""
MIN_CENTER_WELLS = 20
"""The fewest compound wells a plate is centered on; with fewer, its controls."""
NULL_DRAWS = 5
"""How many groups of control wells stand in for each compound in the null."""
NULL_LEVEL = 0.05
"""The share of null groups above the threshold that calls a compound active."""
NOISE_ITERATIONS = 5
"""How many times the compound noise and the active compounds are refined."""
TILT_AMPLITUDE_SECOND_MOMENT = 1 + 0.6**2 / 12
"""The mean square of the simulator's layout amplitudes, uniform on 0.7 to 1.3."""


@dataclass(frozen=True)
class SimulationParameters:
    """The parameters of `cytodxrx.simulation.simulate_profiles` for one screen.

    Attributes
    ----------
    n_features : int
        The effective number of independent features: the participation ratio
        of the correlations of the control wells' noise.
    active_fraction : float
        The share of compounds with an effect.
    effect_size : float
        The standard deviation of an active compound's effect on a feature.
    compound_noise : float
        The noise of compound replicates over that of control wells.
    noise_growth : float
        How much the noise variance of a compound's wells grows per unit of its
        squared effect.
    log_count_sd : float
        The standard deviation of the log cell count within plates.
    plate_scale_sd : float
        The standard deviation of the log scale of a plate around the others.
    planted : cytodxrx.simulation.PlantedArtifacts
        The size of each artifact.
    """

    n_features: int
    active_fraction: float
    effect_size: float
    compound_noise: float
    noise_growth: float
    log_count_sd: float
    plate_scale_sd: float
    planted: PlantedArtifacts

    @classmethod
    def from_row(cls, row: dict[str, float]) -> "SimulationParameters":
        """Build parameters from a flat row, as `as_row` writes it.

        Parameters
        ----------
        row : dict of str to float
            The parameters and the artifact sizes; other keys are ignored.

        Returns
        -------
        SimulationParameters
            The parameters, with the number of features rounded.
        """
        planted = {key: row[key] for key in PlantedArtifacts.__dataclass_fields__}
        fields = {
            key: row[key]
            for key in cls.__dataclass_fields__
            if key not in {"planted", "n_features"}
        }
        n_features = max(round(row["n_features"]), 1)
        return cls(n_features=n_features, **fields, planted=PlantedArtifacts(**planted))

    def as_row(self) -> dict[str, float]:
        """Return the parameters as one flat row, the artifact sizes included."""
        row = asdict(self)
        planted = row.pop("planted")
        return {**row, **planted}

    def simulate(
        self, experiment: Experiment, seed: int = 0, *, drift: float = 0.0
    ) -> SimulatedProfiles:
        """Simulate profiles for a design with these parameters.

        Parameters
        ----------
        experiment : cytodxrx.experiment.Experiment
            The design, which may be the real screen's.
        seed : int, optional
            The seed of the random draws.
        drift : float, optional
            A drift along the imaging order, which is not fitted.

        Returns
        -------
        cytodxrx.simulation.SimulatedProfiles
            The simulated profiles and their truth.
        """
        return simulate_profiles(
            experiment,
            self.planted,
            n_features=self.n_features,
            seed=seed,
            active_fraction=self.active_fraction,
            effect_size=self.effect_size,
            compound_noise=self.compound_noise,
            noise_growth=self.noise_growth,
            log_count_sd=self.log_count_sd,
            plate_scale_sd=self.plate_scale_sd,
            drift=drift,
        )


def _plate_center(values: np.ndarray, context: CorrectionContext) -> np.ndarray:
    """Return each well's plate center: the median of its compound wells.

    The compound wells are many and sit away from the control columns, so their
    median is not moved by a control-column offset, as the controls' median is;
    a plate with fewer than `MIN_CENTER_WELLS` compound wells is centered on its
    controls.
    """
    center = np.zeros_like(values)
    for plate in dict.fromkeys(context.plate):
        on_plate = context.plate == plate
        compounds = on_plate & context.is_compound
        wells = (
            compounds
            if compounds.sum() >= MIN_CENTER_WELLS
            else on_plate & context.is_control
        )
        center[on_plate] = np.median(values[wells], axis=0)
    return center


def _plate_noise(
    residual: np.ndarray,
    context: CorrectionContext,
    cells: list[np.ndarray],
    plates: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return each plate's noise per feature, and its degrees of freedom.

    The noise is the standard deviation of the control wells within their
    cells (plate, column and control), pooled over the plate's cells.
    """
    noise = np.zeros((len(plates), residual.shape[1]))
    degrees = np.zeros(len(plates))
    for index, plate in enumerate(plates):
        on_plate = [cell for cell in cells if context.plate[cell[0]] == plate]
        if on_plate:
            noise[index] = np.sqrt(_pooled_variance(residual, on_plate))
            degrees[index] = sum(len(cell) - 1 for cell in on_plate)
    return noise, np.maximum(degrees, 1)


def _groups(labels: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    """Split the given rows by label, keeping groups of two or more wells."""
    groups = [rows[labels[rows] == label] for label in dict.fromkeys(labels[rows])]
    return [group for group in groups if len(group) >= MIN_REPLICATES]


def _centered_within(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Stack each group's wells minus the group mean."""
    return np.concatenate(
        [values[group] - values[group].mean(axis=0) for group in groups]
    )


def _pooled_variance(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Return the variance within groups, per feature, with n - 1 per group."""
    centered = _centered_within(values, groups)
    degrees = sum(len(group) - 1 for group in groups)
    return (centered**2).sum(axis=0) / degrees


def participation_ratio(noise: np.ndarray) -> float:
    """Return the effective number of independent features of some noise.

    Parameters
    ----------
    noise : numpy.ndarray
        Wells by features, centered.

    Returns
    -------
    float
        ``p**2 / sum(r_ij**2)`` over the correlation matrix ``r`` of ``p``
        features: ``p`` for independent features, 1 when all are one.
    """
    if noise.shape[1] <= 1:
        return float(noise.shape[1])
    correlation = np.corrcoef(noise, rowvar=False)
    return float(len(correlation) ** 2 / np.sum(correlation**2))


def _strength_and_spread(
    noise_units: np.ndarray, groups: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Return each group's mean squared mean and mean variance over features.

    The means are taken from their median over the groups, feature by feature,
    so that a shift shared by all groups does not count as an effect.
    """
    means = np.array([noise_units[group].mean(axis=0) for group in groups])
    means -= np.median(means, axis=0)
    spread = np.array(
        [noise_units[group].var(axis=0, ddof=1).mean() for group in groups]
    )
    return (means**2).mean(axis=1), spread


def _null_groups(
    compounds: list[np.ndarray],
    context: CorrectionContext,
    draws: int,
    seed: int,
    usable: np.ndarray,
) -> list[np.ndarray]:
    """Draw groups of control wells laid out like the compounds' replicates.

    Each compound's replicates are replaced by a control well (one of
    ``usable``) drawn on the same plate as each replicate, ``draws`` times.
    """
    rng = np.random.default_rng(seed)
    controls = {
        plate: np.where(usable & (context.plate == plate))[0]
        for plate in dict.fromkeys(context.plate)
    }
    groups = []
    for _ in range(draws):
        for group in compounds:
            plate_counts: dict[str, int] = {}
            for plate in context.plate[group]:
                plate_counts[plate] = plate_counts.get(plate, 0) + 1
            if any(len(controls[plate]) == 0 for plate in plate_counts):
                continue
            # Sample with replacement so finite control pools are not depleted
            # when a compound has multiple replicates on one plate.
            wells = [
                int(well)
                for plate, count in plate_counts.items()
                for well in rng.choice(controls[plate], size=count, replace=True)
            ]
            if len(set(wells)) >= MIN_REPLICATES:
                groups.append(np.array(wells))
    return groups


def _noise_only(noise_units: np.ndarray, cells: list[np.ndarray]) -> np.ndarray:
    """Take each control cell's mean out of its wells, keeping their variance.

    The wells of a cell (plate, column and control) share its offsets; without
    the cell mean, scaled by ``sqrt(n / (n - 1))``, they hold only the noise.
    """
    noise = noise_units.copy()
    for cell in cells:
        n = len(cell)
        noise[cell] = (noise_units[cell] - noise_units[cell].mean(axis=0)) * np.sqrt(
            n / (n - 1)
        )
    return noise


def _effect_fit(
    noise_units: np.ndarray,
    compounds: list[np.ndarray],
    context: CorrectionContext,
    control_cells: list[np.ndarray],
) -> tuple[float, float, float, float]:
    """Fit the share and size of compound effects against a null of controls.

    A compound's strength is the mean over features of its squared replicate
    mean. The null is the strength of groups of control wells laid out like the
    compounds' replicates (`_null_groups`), with the offsets of their plate and
    column taken out (`_noise_only`), scaled by the compound noise: the median
    variance of the replicates of the compounds below the threshold over that
    of the controls' groups. Compounds above the null's 95th percentile are
    taken as active, and the share of actives is their share less the 5% expected by
    chance (assuming every active compound is above). For the actives, the
    strength is ``s**2 + t (1 + g s**2)`` and the replicate variance
    ``c**2 (1 + g s**2)``, with ``c`` the compound noise and ``t`` its square
    over the number of replicates, which give the effect size ``s`` and the
    noise growth ``g``. Medians keep a few extreme compounds, such as toxic
    ones, from setting the fit.

    Returns
    -------
    tuple of float
        The share of active compounds, their effect size, the compound noise
        (a standard deviation) and the noise growth.
    """
    in_cells = np.zeros(context.n_wells, dtype=bool)
    if control_cells:
        in_cells[np.concatenate(control_cells)] = True
    null = _null_groups(compounds, context, NULL_DRAWS, seed=0, usable=in_cells)
    if not compounds or not null:
        return 0.0, 0.0, 1.0, 0.0
    strength, spread = _strength_and_spread(noise_units, compounds)
    null_strength, null_spread = _strength_and_spread(
        _noise_only(noise_units, control_cells), null
    )
    # the compound noise from the compounds that look inactive: with many
    # actives, whose noise grows with their effect, the median of all would be
    # an active's; the split and the noise are refined together a few times
    active = np.zeros(len(compounds), dtype=bool)
    for _ in range(NOISE_ITERATIONS):
        quiet = spread[~active] if (~active).any() else spread
        noise_variance = float(np.median(quiet) / np.median(null_spread))
        threshold = np.quantile(null_strength * noise_variance, 1 - NULL_LEVEL)
        active = strength > threshold
    share = float(np.clip((active.mean() - NULL_LEVEL) / (1 - NULL_LEVEL), 0, 1))
    if share == 0 or not active.any():
        return 0.0, 0.0, float(np.sqrt(noise_variance)), 0.0
    sizes = np.array([len(group) for group in compounds])[active]
    replicate_noise = noise_variance * float(np.mean(1 / sizes))
    growth_term = max(float(np.median(spread[active])) / noise_variance - 1, 0.0)
    effect_variance = float(np.median(strength[active])) - replicate_noise * (
        1 + growth_term
    )
    if effect_variance <= 0:
        return share, 0.0, float(np.sqrt(noise_variance)), 0.0
    return (
        share,
        float(np.sqrt(effect_variance)),
        float(np.sqrt(noise_variance)),
        growth_term / effect_variance,
    )


def _column_offset(
    noise_units: np.ndarray,
    context: CorrectionContext,
    identity: np.ndarray,
    tilt_variance: float,
) -> float:
    """Measure a control-column offset from differences of control-column means.

    For each plate and control, every pair of columns that hold only controls
    gives the difference of their means, whose square is the offset's variance
    plus that of the noise, ``1 / n_a + 1 / n_b``, plus that of the tilt's two
    column levels, ``2 * tilt_variance``: the tilt correction moves control
    wells by its row levels only, so its column levels stay in them.
    """
    control_columns = set(context.control_only_columns)
    squares = []
    for plate in dict.fromkeys(context.plate):
        controls = (
            (context.plate == plate)
            & context.is_control
            & np.isin(context.column, list(control_columns))
        )
        for label in dict.fromkeys(identity[controls]):
            rows = controls & (identity == label)
            columns = sorted(set(context.column[rows]))
            # the simulator offsets one column of k: over the k (k - 1) / 2
            # pairs, the mean square difference is 2 / k of the offset's
            # variance, so each pair counts k / 2 times its excess
            weight = len(columns) / 2
            for first, a in enumerate(columns):
                for b in columns[first + 1 :]:
                    in_a, in_b = (
                        rows & (context.column == a),
                        rows & (context.column == b),
                    )
                    difference = noise_units[in_a].mean(axis=0) - noise_units[
                        in_b
                    ].mean(axis=0)
                    squares.append(
                        weight
                        * (
                            difference**2
                            - 1 / in_a.sum()
                            - 1 / in_b.sum()
                            - 2 * tilt_variance
                        )
                    )
    if not squares:
        return 0.0
    return float(np.sqrt(max(np.mean(squares), 0.0)))


def _interior_offset(
    noise_units: np.ndarray,
    context: CorrectionContext,
    identity: np.ndarray,
    tilt_variance: float,
) -> float:
    """Measure the control-to-interior offset shared by the plates.

    Each plate's difference between its outer controls and the same control
    among its compounds is the shared offset plus the plate's own; the mean
    over plates, less its sampling variance, estimates the shared offset. The
    tilt's column levels of the outer columns, which the tilt correction leaves
    in control wells, are shared too: their mean over the ``k`` outer columns
    adds ``tilt_variance / k``, which is taken out.
    """
    outer = (context.role != "empty") & ~np.isin(
        context.column, context.compound_columns
    )
    interior = context.is_control & np.isin(context.column, context.compound_columns)
    differences = []
    for plate in dict.fromkeys(context.plate):
        on_plate = context.plate == plate
        for label in dict.fromkeys(identity[outer & on_plate]):
            out = outer & on_plate & (identity == label)
            inside = interior & on_plate & (identity == label)
            if out.sum() >= MIN_REPLICATES and inside.sum() >= MIN_REPLICATES:
                differences.append(
                    noise_units[out].mean(axis=0) - noise_units[inside].mean(axis=0)
                )
    if len(differences) < MIN_REPLICATES:
        return 0.0
    diff_array = np.array(differences)
    n_outer_columns = len(set(context.column[outer]))
    shared = (
        diff_array.mean(axis=0) ** 2
        - diff_array.var(axis=0, ddof=1) / len(diff_array)
        - tilt_variance / n_outer_columns
    )
    return float(np.sqrt(max(np.mean(shared), 0.0)))


def _cell_count_slope(
    noise_units: np.ndarray, context: CorrectionContext, cells: list[np.ndarray]
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Measure the spread of log counts in plates, and of the slopes on them.

    Both are measured on the control wells: compounds that kill cells or change
    both the count and the features are biology. The spread is within plates;
    the slopes within cells of plate, column and control, so that column
    offsets that go with a column's counts are not counted as slopes.

    Returns
    -------
    tuple
        The spread of the log counts, the size of the slopes (their root mean
        square, less what the noise adds), the slope of each feature, and each
        control well's log count less its cell's mean (0 for other wells).
    """
    in_use = context.role != "empty"
    counts = context.cell_count
    usable = in_use & np.isfinite(counts) & (counts > 0)
    no_slopes = np.zeros(noise_units.shape[1])
    if usable.sum() < MIN_REPLICATES:
        return 0.25, 0.0, no_slopes, np.zeros(len(counts))
    log_count = np.full(len(counts), np.nan)
    log_count[usable] = np.log(counts[usable])
    controls = usable & context.is_control
    x = np.zeros(len(counts))
    y = np.zeros_like(noise_units)
    for plate in dict.fromkeys(context.plate[controls]):
        rows = controls & (context.plate == plate)
        x[rows] = log_count[rows] - log_count[rows].mean()
    n_plates_counted = len(set(context.plate[controls]))
    dof = max(int(controls.sum()) - n_plates_counted, 1)
    spread = float(np.sqrt(np.sum(x[controls] ** 2) / dof))
    x[:] = 0
    in_cells = np.zeros(len(counts), dtype=bool)
    for cell in cells:
        rows = cell[controls[cell]]
        if len(rows) >= MIN_REPLICATES:
            in_cells[rows] = True
            x[rows] = log_count[rows] - log_count[rows].mean()
            y[rows] = noise_units[rows] - noise_units[rows].mean(axis=0)
    controls = in_cells
    total = float(np.sum(x[controls] ** 2))
    if total == 0:
        return spread, 0.0, no_slopes, x
    slopes = (x[controls] @ y[controls]) / total
    size = float(np.sqrt(max(np.mean(slopes**2) - 1 / total, 0.0)))
    return spread, size, slopes, x


def fit_simulation_parameters(
    values: np.ndarray, run: CorrectionRun
) -> SimulationParameters:
    """Fit the simulator's parameters to a screen.

    Parameters
    ----------
    values : numpy.ndarray
        Wells by features, in original units, in the rows of ``run.context``.
    run : cytodxrx.correction_pipeline.CorrectionRun
        A run of the corrections on these values. When its test finds a tilt,
        the tilt fit is taken out before the other quantities are measured, and
        its size is the tilt's; otherwise the tilt is 0.

    Returns
    -------
    SimulationParameters
        The fitted parameters, sizes in units of the control wells' noise.
    """
    context = run.context
    in_use = context.role != "empty"
    usable = np.isfinite(values[in_use]).all(axis=0)
    values = values[:, usable]
    center = _plate_center(values, context)

    tilt_shift = np.zeros_like(values)
    tilt = next((r for r in run.results if r.technical_artifact == "tilt"), None)
    # the tilt map is taken out only when its test finds a tilt: fitted to noise,
    # the map is small but not 0
    tilt_fitted = tilt is not None and tilt.shift is not None and found(tilt.evidence)
    if tilt is not None and tilt.shift is not None and found(tilt.evidence):
        tilt_shift = np.where(in_use[:, None], tilt.shift[:, usable], 0)
    residual = np.where(in_use[:, None], values - center + tilt_shift, 0)

    # the noise of each plate and feature: control wells within their plate,
    # column and control, so that no offset and no plate's spread counts
    identity = context.within_kind(context.compound)
    cells = context.within_kind(context.plate, context.column, context.compound)
    control_groups = _groups(cells, np.where(context.is_control)[0])
    plates = list(dict.fromkeys(context.plate[in_use]))
    row_of = [
        {p: i for i, p in enumerate(plates)}.get(plate, 0) for plate in context.plate
    ]
    noise_sd, _ = _plate_noise(residual, context, control_groups, plates)
    keep = (noise_sd > 0).all(axis=0)
    residual, tilt_shift = residual[:, keep], tilt_shift[:, keep]
    # the noise without the cell-count slopes, which would otherwise count as
    # noise and shrink every size measured in its units: the slopes, fitted in
    # units of the noise, are taken out of the control wells, and the noise is
    # measured again
    quiet = residual
    for _ in range(COUNT_ITERATIONS):
        noise_sd, degrees = _plate_noise(quiet, context, control_groups, plates)
        well_noise = np.where(noise_sd > 0, noise_sd, 1)[row_of]
        noise_units = residual / well_noise
        log_count_sd, slope, slopes, centered_count = _cell_count_slope(
            noise_units, context, control_groups
        )
        quiet = residual - np.outer(centered_count, slopes) * well_noise
    tilt_units = tilt_shift / well_noise
    quiet_units = quiet / well_noise
    centered_quiet = _centered_within(quiet_units, control_groups)
    live = centered_quiet.std(axis=0) > 0
    n_features = round(participation_ratio(centered_quiet[:, live]))

    compounds = _groups(identity, np.where(context.is_compound)[0])
    share, size, compound_noise, growth = _effect_fit(
        noise_units, compounds, context, control_groups
    )

    tilt_size = 0.0
    if tilt_fitted:
        plate_variances = [
            tilt_units[(context.plate == plate) & context.is_compound].var(
                axis=0, ddof=1
            )
            for plate in plates
            if ((context.plate == plate) & context.is_compound).sum() > 1
        ]
        if plate_variances:
            variance = np.mean(plate_variances)
            tilt_size = float(np.sqrt(variance / (2 * TILT_AMPLITUDE_SECOND_MOMENT)))
    # the variance of one column level of the tilt, with the layout amplitude
    tilt_variance = tilt_size**2 * TILT_AMPLITUDE_SECOND_MOMENT

    # the spread of the plates' log noise, less the sampling variance of the
    # log of a standard deviation with d degrees of freedom, 1 / (2 d)
    log_scale = np.log(np.where(noise_sd > 0, noise_sd, 1))
    sampling = float(np.mean(1 / (2 * degrees)))
    plate_scale_sd = (
        float(np.sqrt(max(np.mean(log_scale.var(axis=0, ddof=1)) - sampling, 0.0)))
        if len(plates) > 1
        else 0.0
    )

    return SimulationParameters(
        n_features=max(n_features, 1),
        active_fraction=share,
        effect_size=size,
        compound_noise=compound_noise,
        noise_growth=growth,
        log_count_sd=log_count_sd,
        plate_scale_sd=plate_scale_sd,
        planted=PlantedArtifacts(
            tilt=tilt_size,
            control_column_offset=_column_offset(
                noise_units, context, identity, tilt_variance
            ),
            control_interior_offset=_interior_offset(
                noise_units, context, identity, tilt_variance
            ),
            cell_count=slope,
        ),
    )


CORRECTED_PARAMETERS = (
    "active_fraction",
    "effect_size",
    "compound_noise",
    "noise_growth",
    "tilt",
    "control_column_offset",
    "control_interior_offset",
    "cell_count",
)
"""The parameters whose bias is corrected by simulation."""


def fit_profiles(
    profiles: pd.DataFrame,
    experiment: Experiment,
    features: list[str],
    cell_count_column: str | None,
) -> SimulationParameters:
    """Run the corrections on profiles and fit the simulator's parameters.

    Parameters
    ----------
    profiles : pandas.DataFrame
        Well-level profiles.
    experiment : cytodxrx.experiment.Experiment
        Their design.
    features : list of str
        The feature columns.
    cell_count_column : str or None
        The column of each well's cell count.

    Returns
    -------
    SimulationParameters
        The fit, without the correction of `calibrate_to_screen`.
    """
    run = run_corrections(
        profiles,
        experiment,
        features,
        list(CORRECTION_ORDER),
        cell_count_column=cell_count_column,
    )
    return fit_simulation_parameters(profiles[features].to_numpy(dtype=float), run)


def calibrate_to_screen(  # noqa: PLR0913 - the screen and two options
    profiles: pd.DataFrame,
    experiment: Experiment,
    features: list[str],
    cell_count_column: str | None = None,
    *,
    n_simulations: int = 3,
    seed: int = 0,
) -> SimulationParameters:
    """Fit the simulator to a screen, with its biases corrected by simulation.

    The parameters are fitted (`fit_simulation_parameters`), the screen's design
    is simulated with them ``n_simulations`` times, and the simulations are
    fitted the same way. Where the fits of the simulations miss the parameters
    they were drawn with, the parameters are moved the other way by as much:
    ``2 * fitted - mean of the refits``, kept at 0 or above (the share of active
    compounds at most 1). This removes, to first order, what the fit misses,
    such as weak active compounds or the noise in the tilt map.

    Parameters
    ----------
    profiles : pandas.DataFrame
        The screen's well-level profiles.
    experiment : cytodxrx.experiment.Experiment
        Its design.
    features : list of str
        The feature columns.
    cell_count_column : str, optional
        The column of each well's cell count.
    n_simulations : int, optional
        How many simulations measure the bias.
    seed : int, optional
        The seed of the first simulation.

    Returns
    -------
    SimulationParameters
        The corrected parameters.
    """
    fitted = fit_profiles(profiles, experiment, features, cell_count_column)
    refits = []
    for index in range(n_simulations):
        simulated = fitted.simulate(experiment, seed=seed + index)
        refits.append(
            fit_profiles(
                simulated.profiles, experiment, simulated.features, SIMULATED_COUNT
            ).as_row()
        )
    row = fitted.as_row()
    for key in CORRECTED_PARAMETERS:
        refit = float(np.mean([r[key] for r in refits]))
        row[key] = max(2 * row[key] - refit, 0.0)
    row["active_fraction"] = min(row["active_fraction"], 1.0)
    return SimulationParameters.from_row(row)
