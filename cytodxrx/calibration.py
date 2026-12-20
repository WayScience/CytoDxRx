"""Fit the simulator's parameters to a real screen.

`fit_simulation_parameters` measures, on a screen's well-level profiles, the
quantities that `cytodxrx.simulation.simulate_profiles` draws: the well noise,
how many features it effectively has, how many compounds are active and how
strong they are, how the noise of compound wells grows with their effect, the
size of each planted artifact, the spread of the cell counts and of the plate
scales. Every size is in units of the noise of the control wells, as in the
simulator.

The estimates are moments, chosen so that a simulation with these parameters
has, in expectation, the same moments; each one subtracts what the noise alone
would contribute. `tests/test_calibration.py` checks that they recover the
parameters of simulated screens.

Not fitted, and chosen in the simulator:

- the mean of the compound effects (hits sharing a direction), which cannot be
  told apart from a plate-wide shift once plates are centered on their controls;
- the plate centers, which the plate scaling removes;
- the drift along the imaging order, which the tilt and the control offsets
  absorb in part; it is a stress option of the simulator.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import brentq

from cytodxrx.correction import CorrectionContext
from cytodxrx.correction_pipeline import CorrectionRun, found
from cytodxrx.experiment import Experiment
from cytodxrx.simulation import PlantedArtifacts, SimulatedProfiles, simulate_profiles

MAD_TO_STANDARD_DEVIATION = 1.4826
MIN_REPLICATES = 2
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


def _robust_plate_scale(
    values: np.ndarray, context: CorrectionContext
) -> tuple[np.ndarray, np.ndarray]:
    """Return each well's plate center and scale (median and MAD of controls)."""
    center = np.zeros_like(values)
    scale = np.ones_like(values)
    for plate in dict.fromkeys(context.plate):
        on_plate = context.plate == plate
        controls = values[on_plate & context.is_control]
        median = np.median(controls, axis=0)
        mad = np.median(np.abs(controls - median), axis=0)
        center[on_plate] = median
        scale[on_plate] = MAD_TO_STANDARD_DEVIATION * mad
    return center, scale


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
    correlation = np.corrcoef(noise, rowvar=False)
    return float(len(correlation) ** 2 / np.sum(correlation**2))


def _fourth_moment(share: float, size: float, noise: float, growth: float) -> float:
    """Return the fourth moment of replicate means under the simulator's model."""
    s2, t = size**2, noise
    active = (
        3 * s2**2
        + 6 * t * (s2 + 3 * growth * s2**2)
        + 3 * t**2 * (1 + 2 * growth * s2 + 3 * growth**2 * s2**2)
    )
    return (1 - share) * 3 * t**2 + share * active


def _effect_moments(
    noise_units: np.ndarray, compounds: list[np.ndarray]
) -> tuple[float, float, float, float]:
    """Fit the share and size of compound effects from their replicate means.

    A compound's replicate mean is its effect ``e`` (0, or normal with variance
    ``s**2`` for a share ``pi`` of the compounds) plus noise of variance
    ``t * (1 + g * e**2)``, with ``t`` the compound noise over the number of
    replicates and ``g`` the noise growth. The baseline noise and ``g`` come
    from regressing each compound's replicate variance on its squared effect;
    ``pi`` and ``s`` then match the second and fourth moments of the means:
    ``t + pi s**2 (1 + g t)``, and `_fourth_moment`.

    Returns
    -------
    tuple of float
        The share of active compounds, their effect size, the compound noise
        (a standard deviation) and the noise growth.
    """
    means = np.array([noise_units[group].mean(axis=0) for group in compounds])
    means -= means.mean(axis=0)
    within = np.array([noise_units[group].var(axis=0, ddof=1) for group in compounds])
    harmonic = len(compounds) / sum(1 / len(group) for group in compounds)
    effect_squared = np.clip(means**2 - within.mean() / harmonic, 0, None)
    slope, intercept = np.polyfit(effect_squared.ravel(), within.ravel(), 1)
    baseline = max(float(intercept), 1e-6)
    growth = max(float(slope) / baseline, 0.0)
    noise = baseline / harmonic

    second, fourth = float(np.mean(means**2)), float(np.mean(means**4))
    between = second - noise
    if between <= 0:
        return 0.0, 0.0, float(np.sqrt(baseline)), growth

    def share_for(size: float) -> float:
        return between / (size**2 * (1 + growth * noise))

    def mismatch(size: float) -> float:
        return _fourth_moment(share_for(size), size, noise, growth) - fourth

    smallest = float(np.sqrt(between / (1 + growth * noise)))  # where pi = 1
    largest = smallest * 1e3
    if mismatch(smallest) >= 0:
        share, size = 1.0, smallest
    elif mismatch(largest) <= 0:
        share, size = share_for(largest), largest
    else:
        size = float(brentq(mismatch, smallest, largest))
        share = share_for(size)
    return float(share), size, float(np.sqrt(baseline)), growth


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
                        difference**2
                        - 1 / in_a.sum()
                        - 1 / in_b.sum()
                        - 2 * tilt_variance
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
    differences = np.array(differences)
    n_outer_columns = len(set(context.column[outer]))
    shared = (
        differences.mean(axis=0) ** 2
        - differences.var(axis=0, ddof=1) / len(differences)
        - tilt_variance / n_outer_columns
    )
    return float(np.sqrt(max(np.mean(shared), 0.0)))


def _cell_count_slope(
    noise_units: np.ndarray, context: CorrectionContext
) -> tuple[float, float]:
    """Measure the spread of log counts in plates, and of the slopes on them.

    The slopes are fitted on the control wells, within plate, so that compounds
    that change both the count and the features do not count as technical.
    """
    in_use = context.role != "empty"
    counts = context.cell_count
    usable = in_use & np.isfinite(counts) & (counts > 0)
    if usable.sum() < MIN_REPLICATES:
        return 0.25, 0.0
    log_count = np.full(len(counts), np.nan)
    log_count[usable] = np.log(counts[usable])
    centered = np.zeros(len(counts))
    for plate in dict.fromkeys(context.plate[usable]):
        rows = usable & (context.plate == plate)
        centered[rows] = log_count[rows] - log_count[rows].mean()
    spread = float(np.sqrt(np.mean(centered[usable] ** 2)))
    controls = usable & context.is_control
    x = np.zeros(len(counts))
    y = np.zeros_like(noise_units)
    for plate in dict.fromkeys(context.plate[controls]):
        rows = controls & (context.plate == plate)
        x[rows] = log_count[rows] - log_count[rows].mean()
        y[rows] = noise_units[rows] - noise_units[rows].mean(axis=0)
    total = float(np.sum(x[controls] ** 2))
    if total == 0:
        return spread, 0.0
    slopes = (x[controls] @ y[controls]) / total
    return spread, float(np.sqrt(max(np.mean(slopes**2) - 1 / total, 0.0)))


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
    center, scale = _robust_plate_scale(values, context)
    usable = np.isfinite(values[in_use]).all(axis=0) & (scale[in_use] > 0).all(axis=0)
    values, center, scale = values[:, usable], center[:, usable], scale[:, usable]
    z = np.where(in_use[:, None], (values - center) / np.where(scale > 0, scale, 1), 0)

    tilt_shift = np.zeros_like(z)
    tilt = next((r for r in run.results if r.technical_artifact == "tilt"), None)
    # the tilt map is taken out only when its test finds a tilt: fitted to noise,
    # the map is small but not 0
    tilt_fitted = tilt is not None and tilt.shift is not None and found(tilt.evidence)
    if tilt_fitted:
        tilt_shift = np.where(in_use[:, None], tilt.shift[:, usable] / scale, 0)
    residual = z + tilt_shift

    # the noise: control wells within their plate and column
    identity = context.within_kind(context.compound)
    control_rows = np.where(context.is_control)[0]
    cells = context.within_kind(context.plate, context.column, context.compound)
    control_groups = _groups(cells, control_rows)
    noise_sd = np.sqrt(_pooled_variance(residual, control_groups))
    keep = noise_sd > 0
    noise_units = residual[:, keep] / noise_sd[keep]
    n_features = round(
        participation_ratio(_centered_within(noise_units, control_groups))
    )

    compounds = _groups(identity, np.where(context.is_compound)[0])
    share, size, compound_noise, growth = _effect_moments(noise_units, compounds)

    tilt_size = 0.0
    if tilt_fitted:
        variance = np.mean(
            [
                tilt_shift[context.plate == plate][:, keep].var(axis=0)
                / noise_sd[keep] ** 2
                for plate in dict.fromkeys(context.plate[in_use])
            ]
        )
        tilt_size = float(np.sqrt(variance / (2 * TILT_AMPLITUDE_SECOND_MOMENT)))
    # the variance of one column level of the tilt, with the layout amplitude
    tilt_variance = tilt_size**2 * TILT_AMPLITUDE_SECOND_MOMENT

    log_count_sd, slope = _cell_count_slope(noise_units, context)
    first_well = [
        np.argmax(context.plate == plate) for plate in dict.fromkeys(context.plate)
    ]
    log_scale = np.log(scale[first_well][:, keep])
    plate_scale_sd = (
        float(np.sqrt(np.mean(log_scale.var(axis=0, ddof=1))))
        if len(log_scale) > 1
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
