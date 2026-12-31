"""Tests that the documentation keeps up with the package."""

import pkgutil
import re
from pathlib import Path

import cytodxrx

PYTHON_API = Path(__file__).parents[1] / "docs" / "python-api.md"


def test_every_module_is_in_the_python_api_page() -> None:
    # the exact targets of the automodule directives, so that cytodxrx.plate is not
    # taken as documented because cytodxrx.plate_layout is
    documented = set(re.findall(r"automodule:: (\S+)", PYTHON_API.read_text()))
    modules = {
        module.name
        for module in pkgutil.walk_packages(cytodxrx.__path__, "cytodxrx.")
        if not module.ispkg
    }
    assert sorted(modules - documented) == []
    assert sorted(documented - modules) == []
