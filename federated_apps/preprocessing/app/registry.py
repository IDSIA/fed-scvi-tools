"""The pipeline steps this app can run.

One entry per preprocessing step, used by both sides of the federation: the
ClientApp picks ``train``/``evaluate``/``local`` and the strategy picks
``aggregate``.  Adding a step means writing its functions in a ``task_*``
module and adding one line here — nothing else in the app changes.

A step is either

  * federated — ``train`` (local statistics) → ``aggregate`` (server combines
    them into one result array) → ``evaluate`` (each client applies it), or
  * local     — ``local`` only; it still goes through a round so that a
    pipeline stays a single ordered list of steps, and the server just passes a
    dummy array through.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.task_filter_genes import (
    preprocessing_filter_genes_client_evaluate,
    preprocessing_filter_genes_client_train,
    preprocessing_filter_genes_server_aggregate,
)
from app.task_hvg import (
    preprocessing_hvg_client_evaluate,
    preprocessing_hvg_client_train,
    preprocessing_hvg_server_aggregate,
)
from app.task_local import (
    preprocessing_filter_cells_local,
    preprocessing_log1p_local,
    preprocessing_normalize_total_local,
)
from app.task_scale import (
    preprocessing_scale_client_evaluate,
    preprocessing_scale_client_train,
    preprocessing_scale_server_aggregate,
)


@dataclass(frozen=True)
class Step:
    """The functions that make up one preprocessing step."""

    train: Callable[..., list] | None = None
    aggregate: Callable[..., Any] | None = None
    evaluate: Callable[..., Any] | None = None
    local: Callable[..., None] | None = None

    @property
    def is_local(self) -> bool:
        return self.local is not None


STEPS: dict[str, Step] = {
    "filter_cells": Step(local=preprocessing_filter_cells_local),
    "normalize_total": Step(local=preprocessing_normalize_total_local),
    "log1p": Step(local=preprocessing_log1p_local),
    "filter_genes": Step(
        train=preprocessing_filter_genes_client_train,
        aggregate=preprocessing_filter_genes_server_aggregate,
        evaluate=preprocessing_filter_genes_client_evaluate,
    ),
    "hvg": Step(
        train=preprocessing_hvg_client_train,
        aggregate=preprocessing_hvg_server_aggregate,
        evaluate=preprocessing_hvg_client_evaluate,
    ),
    "scale": Step(
        train=preprocessing_scale_client_train,
        aggregate=preprocessing_scale_server_aggregate,
        evaluate=preprocessing_scale_client_evaluate,
    ),
}


def get_step(preprocessing_type: str) -> Step:
    """Look up a step by the ``preprocessing_type`` run-config value."""
    try:
        return STEPS[preprocessing_type]
    except KeyError:
        raise ValueError(
            f"Unknown preprocessing_type: {preprocessing_type!r}. "
            f"Choose one of: {sorted(STEPS)}"
        ) from None
