"""Runtime base-directory helper supporting both source checkout and PyInstaller frozen builds."""

from __future__ import annotations

import pathlib
import sys


def get_base_dir() -> pathlib.Path:
    """Return the root directory containing bundled models and third-party assets."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return pathlib.Path(sys._MEIPASS)
    return pathlib.Path(__file__).resolve().parents[1]
