"""Write files so that a reader sees the old file or the new one, never a part.

A file is written to a staging file of its own next to its final path, then
moved there in one step (`os.replace`).
"""

import os
import tempfile
from pathlib import Path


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
        The caller moves it to ``path`` or deletes it.
    """
    path = Path(path)
    handle, name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".partial"
    )
    os.close(handle)
    return Path(name)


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
