"""Tests for the errors."""

import pytest

from cytodxrx.exceptions import DesignError, ExperimentError, WellNameError


@pytest.mark.parametrize("error", [DesignError, ExperimentError, WellNameError])
def test_every_error_is_a_value_error(error: type[Exception]) -> None:
    assert issubclass(error, ValueError)
