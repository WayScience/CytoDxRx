"""Tests for writing files in one step and locking a folder."""

import os
from pathlib import Path

import pytest

from cytodxrx.atomic_files import (
    FolderInUseError,
    exclusive_lock,
    staging_folder,
    write_atomically,
)


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664], ids=oct)
def test_a_replaced_file_keeps_its_permissions(tmp_path: Path, mode: int) -> None:
    path = tmp_path / "correction_plan.yaml"
    path.write_text("old")
    path.chmod(mode)
    write_atomically(path, "new")
    assert path.read_text() == "new"
    assert path.stat().st_mode & 0o777 == mode


@pytest.mark.parametrize("umask", [0o022, 0o077], ids=oct)
def test_a_new_file_gets_the_mode_of_a_new_file(tmp_path: Path, umask: int) -> None:
    previous = os.umask(umask)
    try:
        write_atomically(tmp_path / "report.html", "new")
        (tmp_path / "plain.html").write_text("new")
    finally:
        os.umask(previous)
    assert (tmp_path / "report.html").stat().st_mode & 0o777 == 0o666 & ~umask
    assert (tmp_path / "report.html").stat().st_mode == (
        (tmp_path / "plain.html").stat().st_mode
    )


def test_a_staging_folder_keeps_the_name_and_is_removed(tmp_path: Path) -> None:
    with staging_folder(tmp_path / "corrected.csv.gz") as staged:
        assert staged.name == "corrected.csv.gz"
        assert staged.parent.parent == tmp_path
        staged.write_text("left behind")
    assert list(tmp_path.iterdir()) == []


def test_a_lock_is_held_until_released(tmp_path: Path) -> None:
    lock = tmp_path / ".lock"
    with (
        exclusive_lock(lock, "the folder"),
        pytest.raises(FolderInUseError, match="the folder is in use"),
        exclusive_lock(lock, "the folder"),
    ):
        pass
    with exclusive_lock(lock, "the folder"):
        pass
