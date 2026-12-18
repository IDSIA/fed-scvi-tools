"""Model-agnostic helpers: run-config parsing, dummy data, weights, evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from anndata import AnnData


# ============================================================
# Run-config parsing
#
# Values passed as `--run-config "k='v'"` arrive as strings, so every one of
# them has to be converted before use — bool("False") is True.
# ============================================================

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_EMPTY_VALUES = (None, "", "None", "none", "null")


def config_bool(config: dict[str, Any], key: str, default: bool = False) -> bool:
    """Read a boolean run-config value."""
    value = config.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_STRINGS
    return bool(value)


def config_float(config: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Read a numeric run-config value as a float."""
    value = config.get(key, default)
    if value in _EMPTY_VALUES:
        return float(default)
    return float(value)


def config_int(config: dict[str, Any], key: str, default: int = 0) -> int:
    """Read a numeric run-config value as an int."""
    return int(config_float(config, key, default))


# ============================================================
# Data helpers shared by the architectures
# ============================================================


def as_categorical(adata: AnnData, column: str, categories: list[str]) -> None:
    """Pin an obs column to the federation-wide category list, in place.

    Every client must encode the same categories in the same order: scvi-tools
    turns them into one-hot covariates, so a different order on one client would
    silently mean different weights for the same coordinate.
    """
    if column not in adata.obs.columns:
        raise ValueError(
            f"obs column {column!r} not found; the metadata says the federation "
            f"uses it as a categorical covariate"
        )
    unknown = set(adata.obs[column].astype(str)) - set(map(str, categories))
    if unknown:
        raise ValueError(
            f"obs column {column!r} has values not in metadata.json: {sorted(unknown)[:5]}"
        )
    adata.obs[column] = pd.Categorical(
        adata.obs[column].astype(str), categories=[str(c) for c in categories]
    )


def make_dummy_adata(
    genes: list[str],
    batch_labels: list[str],
    *,
    batch_key: str,
    counts_layer: str = "counts",
    n_cells: int | None = None,
) -> AnnData:
    """Empty AnnData with the federation's genes and batches, for server-side init.

    scvi-tools warns (and can fail) when a category has fewer than 3 cells, hence
    three dummy cells per batch by default.  Only the shapes matter: the weights
    are overwritten with the aggregated ones at the end of every round.
    """
    n_cells = n_cells or 3 * len(batch_labels)
    adata = AnnData(
        X=np.zeros((n_cells, len(genes)), dtype=np.float32),
        obs=pd.DataFrame(
            {batch_key: pd.Categorical(
                [batch_labels[i % len(batch_labels)] for i in range(n_cells)],
                categories=batch_labels,
            )},
            index=pd.Index([f"dummy_cell_{i}" for i in range(n_cells)], dtype="object"),
        ),
        var=pd.DataFrame(index=pd.Index(genes, dtype="object")),
    )
    adata.layers[counts_layer] = adata.X.copy()
    return adata


def scvi_model_kwargs(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Constructor arguments shared by SCVI and SCANVI, read from the run config.

    Keeping them in one place is what makes the server and every client build
    architecturally identical models.  0 means "not set": scvi-tools' own default
    is used instead.
    """
    config = config or {}

    arch: dict[str, Any] = {
        "use_layer_norm": config.get("use_layer_norm", "both"),
        "use_batch_norm": config.get("use_batch_norm", "none"),
        "encode_covariates": config_bool(config, "encode_covariates", True),
        "dropout_rate": config_float(config, "dropout_rate", 0.2),
    }
    for key in ("n_layers", "n_latent", "n_hidden"):
        value = config_int(config, key, 0)
        if value > 0:
            arch[key] = value
    return arch


# ============================================================
# Model weights
# ============================================================


def get_weights(model) -> list[np.ndarray]:
    """Model parameters as NumPy arrays, in state_dict order.

    scvi-tools models wrap the torch module in `model.module`; buffers (such as
    BatchNorm running statistics) are part of the state dict and are federated
    together with the trainable parameters.
    """
    return [v.detach().cpu().numpy() for v in model.module.state_dict().values()]


def set_weights(model, weights: list[np.ndarray]) -> None:
    """Load NumPy arrays into a model, in the order `get_weights` returns them.

    strict=True, so a mismatch between server and client architectures fails
    here instead of producing a silently wrong model.
    """
    state_dict = model.module.state_dict()
    if len(weights) != len(state_dict):
        raise ValueError(
            f"received {len(weights)} arrays for {len(state_dict)} state_dict entries — "
            "server and client models differ"
        )
    model.module.load_state_dict(
        {key: torch.as_tensor(weight) for key, weight in zip(state_dict.keys(), weights)},
        strict=True,
    )


def release_manager_store(model) -> None:
    """Drop scvi-tools' AnnDataManager registries for this model.

    setup_anndata registers a manager on the model class, and the manager keeps
    its AnnData alive for the whole process. Clients rebuild the model every
    round, so without this each actor grows by the size of its data per round
    (~0.8 GB on BMMC) until Ray kills it for memory pressure. A client holds one
    model per call, so clearing the registries wholesale is safe here.
    """
    model_cls = type(model)
    model_cls._setup_adata_manager_store.clear()
    model_cls._per_instance_manager_store.clear()


# ============================================================
# Evaluation
# ============================================================


def get_loss(model, adata: AnnData | None = None, dataloader=None) -> float:
    """Loss used for the reported metrics: the negative ELBO, so lower is better.

    scvi-tools returns the ELBO itself (negative for these models), and early
    stopping, the loss curves and the Optuna objective all minimise this value.

    Computed in eval mode. get_elbo does not switch modes, and a model built
    fresh by the client is in train mode, so the validation loss used to be
    computed with dropout active: a noisy estimate, biased upwards. The mode is
    restored afterwards, so calling this mid-training (the centralised baseline
    does) leaves training untouched.

    ``dataloader`` is for callers whose module sits on the GPU mid-training:
    get_elbo's own loader yields CPU tensors and MULTIVAE.inference does not move
    them.
    """
    was_training = model.module.training
    model.module.eval()
    try:
        if dataloader is not None:
            return -float(model.get_elbo(dataloader=dataloader))
        return -float(model.get_elbo(adata))
    finally:
        model.module.train(was_training)


def kl_weight_for_round(kl_warmup_rounds: int, server_round: int) -> float | None:
    """KL weight this round should use, or None to keep scvi-tools' own schedule.

    The client rebuilds model and trainer every round, so scvi-tools' warmup
    restarts from zero each round and never reaches its target (~0.01 of the
    intended weight with a few local epochs). kl_warmup_rounds < 0 keeps that
    legacy behaviour, 0 means weight 1 from round 1, N ramps linearly from 0
    (round 1) to 1 (round N+1).
    """
    if kl_warmup_rounds < 0:
        return None
    if kl_warmup_rounds == 0:
        return 1.0
    return min(1.0, (server_round - 1) / kl_warmup_rounds)
