"""Write files so that a reader sees the old file or the new one, never a part.

A file is written to a staging file of its own next to its final path, then
moved there in one step (`move_into_place`). The staging file stays writable
while it is written; just before the move it gets the permissions the file it
replaces had, or those of a new file, so a read-only output can still be
replaced where its folder allows it.
"""

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

NEW_FILE_MODE = 0o666
"""The mode of a new file before the umask, as `open` uses."""


def _new_file_mode() -> int:
    """Return the mode a new file gets: `NEW_FILE_MODE` less the umask."""
    umask = os.umask(0)
    os.umask(umask)
    return NEW_FILE_MODE & ~umask


def staging_path(path: str | Path) -> Path:
    """Create an empty staging file next to a path and return it.

    Parameters
    ----------
    path : str or pathlib.Path
        The final path.

    Returns
    -------
    pathlib.Path
        A new, empty file in the same folder, named ``<name>.<random>.partial``
        and created exclusively, so it is neither an existing file nor another
        run's. Only its owner can read and write it. The caller moves it to
        ``path`` with `move_into_place`, or deletes it.
    """
    path = Path(path)
    handle, name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".partial"
    )
    os.close(handle)
    return Path(name)


def final_mode(path: str | Path) -> int:
    """Return the permissions a file written to ``path`` should get.

    Parameters
    ----------
    path : str or pathlib.Path
        The final path.

    Returns
    -------
    int
        Those of the file at ``path`` if there is one, else those of a new file.
    """
    try:
        return Path(path).stat().st_mode & 0o7777
    except FileNotFoundError:
        return _new_file_mode()


def move_into_place(staged: str | Path, path: str | Path) -> Path:
    """Give a written staging file its final permissions and move it to ``path``.

    Parameters
    ----------
    staged : str or pathlib.Path
        The staging file, written in full, in the folder of ``path``.
    path : str or pathlib.Path
        The final path; a file there is replaced in one step.

    Returns
    -------
    pathlib.Path
        The final path.
    """
    Path(staged).chmod(final_mode(path))
    os.replace(staged, path)
    return Path(path)


@contextmanager
def staging_folder(path: str | Path) -> Iterator[Path]:
    """Give a staging path with the same name as ``path``, in a folder of its own.

    Use it when a writer reads the file name, as pandas does to choose a
    compression from ``.gz``.

    Parameters
    ----------
    path : str or pathlib.Path
        The final path.

    Yields
    ------
    pathlib.Path
        ``<folder>/<name>``, where ``<folder>`` is new, created exclusively next
        to ``path``, and deleted with what is left in it on exit.
    """
    path = Path(path)
    folder = Path(
        tempfile.mkdtemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    )
    try:
        yield folder / path.name
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def write_atomically(path: str | Path, data: str | bytes) -> Path:
    """Write a file in one step: through a staging file next to it.

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write; it is replaced if it exists.
    data : str or bytes
        The contents; text is written as UTF-8.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = Path(path)
    staged = staging_path(path)
    try:
        if isinstance(data, str):
            staged.write_text(data, encoding="utf-8")
        else:
            staged.write_bytes(data)
        move_into_place(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return path
