"""Tests that the documentation keeps up with the package."""

import pkgutil
from pathlib import Path

import cytodxrx

PYTHON_API = Path(__file__).parents[1] / "docs" / "python-api.md"


def test_every_module_is_in_the_python_api_page() -> None:
    page = PYTHON_API.read_text()
    modules = [
        module.name
        for module in pkgutil.walk_packages(cytodxrx.__path__, "cytodxrx.")
        if not module.ispkg
    ]
    missing = [name for name in modules if name not in page]
    assert missing == []
