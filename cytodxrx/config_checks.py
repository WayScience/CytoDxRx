"""Strict reading of the YAML files (experiment and plan) and checks of their keys."""

from collections.abc import Set

import yaml

_MERGE_TAG = "tag:yaml.org,2002:merge"


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses a key given twice in one mapping."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """Build a mapping, refusing duplicate keys at any depth.

        The keys written in the mapping are compared, and so are those of every
        mapping a merge key (``<<``) brings in; an explicit key may still override
        a merged one, as YAML allows. A key that cannot be a mapping key (such as
        a list) is refused too.
        """
        self._check_unique_keys(node, deep=deep)
        return super().construct_mapping(node, deep=deep)

    def _check_unique_keys(self, node: yaml.MappingNode, *, deep: bool) -> None:
        """Refuse a key written twice in this mapping or in a merged mapping."""
        seen = set()
        for key_node, value_node in node.value:
            if key_node.tag == _MERGE_TAG:
                # a merge source is one mapping or a list of them; each is
                # flattened into this mapping without passing through here
                sources = (
                    value_node.value
                    if isinstance(value_node, yaml.SequenceNode)
                    else [value_node]
                )
                for source in sources:
                    if isinstance(source, yaml.MappingNode):
                        self._check_unique_keys(source, deep=deep)
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                repeated = key in seen
            except TypeError:
                msg = f"the key {key!r} cannot be a mapping key{key_node.start_mark}"
                raise yaml.constructor.ConstructorError(None, None, msg) from None
            if repeated:
                msg = f"the key {key!r} is given twice{key_node.start_mark}"
                raise yaml.constructor.ConstructorError(None, None, msg)
            seen.add(key)


def load_yaml(text: str, what: str, error: type[ValueError]) -> object:
    """Parse YAML strictly: a key given twice in a mapping is an error.

    A safe loader keeps only the last of two equal keys, so a second
    ``status: approved`` would silently override ``status: rejected``.

    Parameters
    ----------
    text : str
        The YAML text.
    what : str
        What the text is, for messages.
    error : type
        The error to raise, such as ``CorrectionPlanError``.

    Returns
    -------
    object
        The parsed value.

    Raises
    ------
    ValueError
        As ``error``, if the text is not valid YAML or repeats a key.
    """
    try:
        return yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as problem:
        msg = f"{what} could not be read: {problem}"
        raise error(msg) from problem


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
    not_text = [key for key in table if not isinstance(key, str)]
    if not_text:
        msg = f"{what} has keys that are not text: {not_text}"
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
