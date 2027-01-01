"""The numbers that CytoDxRx decides with, in one place.

Every decision that turns a statistic into a yes or a no uses a number from this
module, and the reports and the correction plan record the numbers they used.
"""

SIGNIFICANCE_LEVEL = 0.01
"""A test finds an effect when its p-value is at or below this level.

When one question is asked of several plate layouts, the level is divided by the
number of tests (Bonferroni), so the chance of any false finding stays at or below
it.
"""

N_PERMUTATIONS = 999
"""The number of shuffles in a permutation test (Marriott 1979; Jöckel 1986).

With 999 shuffles and Phipson & Smyth (2010) ``p = (1 + b) / (1 + B)``, the
p-value resolution is 0.001, avoiding the severe Monte Carlo power loss of 199
shuffles at ``alpha = 0.01``.
"""

RANDOM_SEED = 0
"""The seed of every random number generator, so that runs repeat exactly."""

MIN_WELLS_PER_GROUP = 2
"""The fewest wells that define a distribution, for example a control column."""

MIN_CONTROL_WELLS_PER_PLATE = 3
"""The fewest control wells a plate needs to be scaled on its controls."""

MIN_INTERIOR_CONTROLS_PER_LAYOUT = 16
"""The fewest control wells among the compounds of a plate layout that the design
study found enough to test the control-to-interior offset.

With 16 DMSO wells among the compounds, an offset of half the well noise was found
in 95 to 100% of simulated screens calibrated to three real ones; with 4 or 8, in
60 to 88%. Inspect warns below it; see ``docs/design.md``.
"""

MIN_CONTROL_WELLS_FOR_CELL_COUNT = 48
"""The fewest control wells per plate with which the design study found the cell-count
test reliable.

With 48 (two control columns and 16 among the compounds of a 384-well plate), a
slope of one noise unit per unit of log count was found in 98 to 100% of screens;
with 16, in 22 to 68%. Inspect warns below it; see ``docs/design.md``.
"""

MIN_ABS_COEFFICIENT_OF_VARIATION = 1e-3
"""A feature varies in the controls of a plate when its MAD over median is above this.

A feature that does not vary on every plate cannot be scaled, so the corrections
that need plate scaling leave it unchanged.
"""

MAD_TO_STANDARD_DEVIATION = 1.4826
"""The factor that turns a median absolute deviation into a standard deviation."""

SCALE_EPSILON = 1e-18
"""Added to a plate scale before dividing by it, as pycytominer does."""

CELL_COUNT_WINSOR_QUANTILES = (0.05, 0.95)
"""The cell-count covariate is clipped to these quantiles of its plate."""

TILT_BACKFIT_ITERATIONS = 6
"""The number of backfitting passes of the row and column levels of the tilt map."""

N_BOOTSTRAP = 200
"""The number of bootstrap resamples for the standard error of an amplitude."""
