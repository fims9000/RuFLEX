"""Local filesystem paths with transparent Windows long-path support."""

from __future__ import annotations

import os
from pathlib import Path
import time


def display_path(path: Path) -> Path:
    """Keep Windows implementation prefixes out of user-facing project paths."""
    value = str(path)
    if os.name == "nt":
        if value[:8].lower() == "\\\\?\\unc\\":
            return Path("\\\\" + value[8:])
        if value.startswith("\\\\?\\"):
            return Path(value[4:])
    return Path(path)


def filesystem_path(path: Path) -> Path:
    """Normalize an absolute path without following links, then extend on Windows."""
    absolute = Path(os.path.abspath(Path(path).expanduser()))
    value = str(absolute)
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return absolute
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def replace_file(source: Path, destination: Path) -> None:
    """Bound Windows sharing violations while retaining atomic replacement."""
    for attempt, delay in enumerate((0.02, 0.04, 0.08, 0.16, None)):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            # Status polling briefly opens the old file without delete sharing.
            time.sleep(delay)
