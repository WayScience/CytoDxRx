"""The numbers that CytoDxRx decides with, in one place.

Every decision that turns a statistic into a yes or a no uses a number from this
module, and the reports and the correction plan record the numbers they used.
"""

SIGNIFICANCE_LEVEL = 0.01
"""A test finds an effect when its p-value is below this level.

When one question is asked of several plate layouts, the level is divided by the
number of tests (Bonferroni), so the chance of any false finding stays at or below
it.
"""

N_PERMUTATIONS = 199
"""The number of shuffles in a permutation test.

With 199 shuffles the smallest possible p-value is 1 / 200 = 0.005, below
`SIGNIFICANCE_LEVEL`.
"""

RANDOM_SEED = 0
"""The seed of every random number generator, so that runs repeat exactly."""

MIN_WELLS_PER_GROUP = 2
"""The fewest wells that define a distribution, for example a control column."""

MIN_CONTROL_WELLS_PER_PLATE = 3
"""The fewest control wells a plate needs to be scaled on its controls."""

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
