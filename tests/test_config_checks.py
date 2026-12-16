"""Tests of the strict reading of the YAML files."""

import subprocess
import sys

import pytest

from cytodxrx.config_checks import check_keys, load_yaml


class FileError(ValueError):
    """The error the caller asks for."""


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a: 1\na: 2\n", "'a' is given twice"),
        ("a:\n  b: 1\n  b: 2\n", "'b' is given twice"),
        (
            "entries:\n  - status: rejected\n    status: approved\n",
            "'status' is given twice",
        ),
        ("a: [1\n", "could not be read"),
        ("? [a, b]\n: 1\n", "cannot be a mapping key"),
        ("m: {<<: {plate: Old, plate: New}, map: Map}\n", "'plate' is given twice"),
        ("m: {<<: [{a: 1}, {b: 1, b: 2}], c: 3}\n", "'b' is given twice"),
    ],
    ids=[
        "top level",
        "nested",
        "in a list",
        "not YAML",
        "unhashable key",
        "in a merge source",
        "in a list of merge sources",
    ],
)
def test_a_repeated_key_or_bad_yaml_is_the_callers_error(
    text: str, message: str
) -> None:
    with pytest.raises(FileError, match=message):
        load_yaml(text, "the file", FileError)


def test_unique_keys_load_as_usual() -> None:
    assert load_yaml("a: 1\nb: [1, 2]\n", "the file", FileError) == {
        "a": 1,
        "b": [1, 2],
    }


def test_merge_keys_load_and_explicit_keys_override_them() -> None:
    text = "base: &base {plate: Plate, map: Old}\ncolumns: {<<: *base, map: Map}\n"
    loaded = load_yaml(text, "the file", FileError)
    assert loaded["columns"] == {"plate": "Plate", "map": "Map"}


def test_keys_that_are_not_text_are_the_callers_error() -> None:
    with pytest.raises(FileError, match="not text"):
        check_keys({2024: 1, "colour": 2}, {"a"}, set(), "the file", FileError)


def test_importing_discover_leaves_the_plotting_backend_alone() -> None:
    code = (
        "import matplotlib; matplotlib.use('svg');"
        "import cytodxrx.discover, cytodxrx.report;"
        "assert matplotlib.get_backend() == 'svg', matplotlib.get_backend()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
