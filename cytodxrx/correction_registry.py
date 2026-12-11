"""The registry of corrections and the fixed order in which they are fitted.

The order follows the dependencies of the corrections:

1. ``control_column_offset``: line up the control columns of each plate.
2. ``control_interior_offset``: match the control columns to the interior.
3. ``cell_count``: remove the effect of the number of cells.
4. ``tilt``: remove the row-plus-column map.

The two control-column corrections work in original units.
The cell-count and tilt corrections work on values scaled per plate on their
controls, with one scale fitted after the control-column corrections.
"""

from cytodxrx.correction import Correction

CORRECTION_ORDER: tuple[str, ...] = (
    "control_column_offset",
    "control_interior_offset",
    "cell_count",
    "tilt",
)

_REGISTRY: dict[str, type[Correction]] = {}


def register_correction(correction_class: type[Correction]) -> type[Correction]:
    """Register a correction class under the name of its artifact.

    Parameters
    ----------
    correction_class : type
        A subclass of `cytodxrx.correction.Correction`.

    Returns
    -------
    type
        The same class, so this can be used as a decorator.

    Raises
    ------
    ValueError
        If the artifact is not in `CORRECTION_ORDER` or is registered twice.
    """
    name = correction_class.technical_artifact
    if name not in CORRECTION_ORDER:
        msg = f"{name!r} is not in the correction order {CORRECTION_ORDER}"
        raise ValueError(msg)
    if name in _REGISTRY and _REGISTRY[name] is not correction_class:
        msg = f"a correction for {name!r} is already registered"
        raise ValueError(msg)
    _REGISTRY[name] = correction_class
    return correction_class


def correction_class(technical_artifact: str) -> type[Correction]:
    """Return the correction class of an artifact.

    Parameters
    ----------
    technical_artifact : str
        The artifact, such as ``tilt``.

    Returns
    -------
    type
        The registered subclass of `cytodxrx.correction.Correction`.

    Raises
    ------
    KeyError
        If no correction is registered for the artifact.
    """
    _load_builtin_corrections()
    if technical_artifact not in _REGISTRY:
        known = list(CORRECTION_ORDER)
        msg = f"no correction for {technical_artifact!r}; the corrections are {known}"
        raise KeyError(msg)
    return _REGISTRY[technical_artifact]


def ordered(technical_artifacts: set[str] | list[str]) -> list[str]:
    """Put artifacts in the fixed correction order.

    Parameters
    ----------
    technical_artifacts : set or list of str
        Artifacts from `CORRECTION_ORDER`.

    Returns
    -------
    list of str
        The same artifacts, in the order of `CORRECTION_ORDER`.

    Raises
    ------
    KeyError
        If an artifact is not in `CORRECTION_ORDER`.
    """
    unknown = sorted(set(technical_artifacts) - set(CORRECTION_ORDER))
    if unknown:
        msg = (
            f"no correction for {unknown}; the corrections are {list(CORRECTION_ORDER)}"
        )
        raise KeyError(msg)
    return [name for name in CORRECTION_ORDER if name in set(technical_artifacts)]


def _load_builtin_corrections() -> None:
    """Import the modules of the built-in corrections, which register them."""
    import cytodxrx.corrections  # noqa: F401, PLC0415
