"""The errors that CytoDxRx raises.

Each one is a ``ValueError``, so ``except ValueError`` catches all of them.
"""


class WellNameError(ValueError):
    """A well name is malformed or lies outside the plate format."""


class DesignError(ValueError):
    """The platemaps cannot be turned into a valid design table."""


class ExperimentError(ValueError):
    """Profiles do not match the experiment they are meant to describe."""
