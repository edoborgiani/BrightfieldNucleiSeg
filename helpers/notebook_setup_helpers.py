"""Setup helpers for the brightfield nuclei segmentation notebook."""

from __future__ import annotations

import importlib
import sys
from typing import Any


def check_python_version() -> None:
    """Print the Python version in use."""
    version = sys.version_info
    print(f"Python {version[0]}.{version[1]}.{version[2]} detected.")


def load_notebook_setup(enable_napari_interactive: bool = True) -> dict[str, Any]:
    """Import the notebook libraries and return them as a globals-ready dict."""
    check_python_version()
    try:
        from IPython import get_ipython

        ipython = get_ipython()
        if ipython is not None:
            ipython.run_line_magic("gui", "qt")
    except Exception:
        pass

    imported: dict[str, Any] = {}
    imported["os"] = importlib.import_module("os")
    imported["np"] = importlib.import_module("numpy")
    imported["pd"] = importlib.import_module("pandas")
    imported["plt"] = importlib.import_module("matplotlib.pyplot")
    imported["napari"] = importlib.import_module("napari")
    imported["tqdm"] = importlib.import_module("tqdm.auto").tqdm

    settings = importlib.import_module("napari.settings").get_settings()
    if enable_napari_interactive:
        settings.application.ipy_interactive = True
    imported["settings"] = settings

    print("Libraries loaded successfully.")
    return imported
