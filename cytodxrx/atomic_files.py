"""Write files so that a reader sees the old file or the new one, never a part.

A file is written to a staging file of its own next to its final path, then
moved there in one step (`os.replace`). A staged file gets the permissions the
file it replaces had, or those of a new file. `exclusive_lock` keeps two
processes from writing the same results at once.
"""

import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

NEW_FILE_MODE = 0o666
"""The mode of a new file before the umask, as `open` uses."""


class FolderInUseError(RuntimeError):
    """Another process holds the lock of a folder."""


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
        A new file in the same folder, named ``<name>.<random>.partial`` and
        created exclusively, so it is neither an existing file nor another run's.
        It has the permissions of ``path`` if that exists, else those of a new
        file. The caller moves it to ``path`` or deletes it.
    """
    path = Path(path)
    handle, name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".partial"
    )
    os.close(handle)
    try:
        mode = path.stat().st_mode & 0o7777
    except FileNotFoundError:
        mode = _new_file_mode()
    Path(name).chmod(mode)
    return Path(name)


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


@contextmanager
def exclusive_lock(path: str | Path, what: str) -> Iterator[None]:
    """Hold a lock on a file for as long as the context lasts.

    The operating system releases the lock when the process ends, so a run that
    is killed leaves no stale lock. The lock file itself is kept.

    Parameters
    ----------
    path : str or pathlib.Path
        The lock file; it is created if needed.
    what : str
        What is locked, for the message.

    Yields
    ------
    None
        While the lock is held.

    Raises
    ------
    FolderInUseError
        If another process, or another open of the file, holds the lock.
    """
    with Path(path).open("a+b") as handle:
        handle.seek(0)
        try:
            if sys.platform == "win32":
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as problem:
            msg = f"{what} is in use by another run; wait for it to finish"
            raise FolderInUseError(msg) from problem
        try:
            yield
        finally:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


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
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return path
