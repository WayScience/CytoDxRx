"""Run every example of docs/statistics.md, so the document and the code agree."""

import doctest
from pathlib import Path

STATISTICS = Path(__file__).parents[1] / "docs" / "statistics.md"


def test_the_examples_of_statistics_md_run_as_written() -> None:
    result = doctest.testfile(
        str(STATISTICS),
        module_relative=False,
        optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS,
    )
    assert result.attempted > 0
    assert result.failed == 0
