"""The architectures available in this app, keyed by the ``model_type`` run-config value.

A module listed here that is not present on disk disables its architecture and
leaves the rest of the app working — ``task_totalvi.py`` is not shipped to
every collaborator, and the app must still run scVI and scANVI without it.
"""

from __future__ import annotations

import importlib

from app.architecture import Architecture

_MODULES = ("task_scvi", "task_scanvi", "task_totalvi", "task_multivi")

ARCHITECTURES: dict[str, Architecture] = {}
_MISSING: dict[str, str] = {}

for _module_name in _MODULES:
    try:
        _module = importlib.import_module(f"app.{_module_name}")
    except ModuleNotFoundError as _err:
        # Only swallow the absence of the task module itself; a missing
        # third-party dependency inside it is a real error.
        if _err.name not in (f"app.{_module_name}", _module_name):
            raise
        _MISSING[_module_name] = str(_err)
        continue
    _arch = _module.ARCHITECTURE
    ARCHITECTURES[_arch.name] = _arch


def get_architecture(model_type: str) -> Architecture:
    """Look up an architecture by ``model_type``."""
    try:
        return ARCHITECTURES[model_type]
    except KeyError:
        known = sorted(ARCHITECTURES)
        absent = f" (not installed: {sorted(_MISSING)})" if _MISSING else ""
        raise ValueError(
            f"Unknown model_type: {model_type!r}. Available: {known}{absent}"
        ) from None
