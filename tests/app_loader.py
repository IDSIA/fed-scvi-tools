"""Import an app package by path.

All three Flower apps ship a package called `app`, so only one of them can be
imported at a time in a single process; this swaps the one that is loaded.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARMONIZATION = ROOT / "federated_apps" / "harmonization"
PREPROCESSING = ROOT / "federated_apps" / "preprocessing"
TRAINING = ROOT / "federated_apps" / "training"


def import_app_module(app_root: Path, module: str):
    """Import ``app.<module>`` from *app_root*, replacing any other app package."""
    for name in [n for n in sys.modules if n == "app" or n.startswith("app.")]:
        del sys.modules[name]
    sys.path.insert(0, str(app_root))
    try:
        importlib.invalidate_caches()
        return importlib.import_module(f"app.{module}")
    finally:
        sys.path.remove(str(app_root))
