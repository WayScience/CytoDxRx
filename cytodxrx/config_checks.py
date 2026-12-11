"""Strict checks of the mappings read from the YAML files (experiment and plan)."""

from collections.abc import Set


def check_keys(
    table: object,
    required: Set[str],
    optional: Set[str],
    what: str,
    error: type[ValueError],
) -> dict:
    """Check that a parsed YAML mapping has the required keys and no others.

    Parameters
    ----------
    table : object
        The parsed value.
    required : set of str
        Keys that must be present.
    optional : set of str
        Keys that may be present.
    what : str
        What the mapping is, for messages.
    error : type
        The error to raise, such as ``ExperimentFileError``.

    Returns
    -------
    dict
        ``table``, when it passes.

    Raises
    ------
    ValueError
        As ``error``, if ``table`` is not a mapping, lacks a required key, or has
        a key that is neither required nor optional.
    """
    if not isinstance(table, dict):
        msg = f"{what} must be a mapping, got {table!r}"
        raise error(msg)
    missing = sorted(set(required) - set(table))
    unknown = sorted(set(table) - set(required) - set(optional))
    if missing:
        msg = f"{what} is missing {missing}"
        raise error(msg)
    if unknown:
        known = sorted(set(required) | set(optional))
        msg = f"{what} has unknown keys {unknown}; the keys are {known}"
        raise error(msg)
    return table
