"""TOTALVI — joint model of gene counts and surface protein counts (CITE-seq)."""

from __future__ import annotations

from typing import Any

import numpy as np
import scvi
from anndata import AnnData

from app.architecture import Architecture
from app.task_utils import as_categorical, config_float, make_dummy_adata


class TotalviArchitecture(Architecture):
    name = "totalvi"
    required_metadata = ("genes", "batch_labels", "n_proteins")

    def setup_kwargs(self, meta: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        return {
            "batch_key": config.get("batch_key") or "batch",
            "layer": config.get("counts_layer") or "counts",
            "protein_expression_obsm_key": config.get("protein_obsm_key") or "protein_counts",
        }

    def model_kwargs(self, config: dict[str, Any]) -> dict[str, Any]:
        """TOTALVI's constructor takes different architecture arguments from SCVI's.

        dropout_rate / use_layer_norm / use_batch_norm / encode_covariates are not
        part of its public API, and the layer count is split between encoder and
        decoder, so the shared scvi_model_kwargs does not apply here.
        """
        arch: dict[str, Any] = {}
        n_latent = config_float(config, "n_latent", 0)
        if n_latent > 0:
            arch["n_latent"] = int(n_latent)
        n_layers = config_float(config, "n_layers", 0)
        if n_layers > 0:
            arch["n_layers_encoder"] = int(n_layers)
            arch["n_layers_decoder"] = int(n_layers)
        n_hidden = config_float(config, "n_hidden", 0)
        if n_hidden > 0:
            arch["n_hidden"] = int(n_hidden)
        return arch

    def create(self, adata: AnnData, meta: dict[str, Any], config: dict[str, Any], seed: int):
        scvi.settings.seed = seed
        setup = self.setup_kwargs(meta, config)
        as_categorical(adata, setup["batch_key"], meta["batch_labels"])
        scvi.model.TOTALVI.setup_anndata(adata, **setup)
        return scvi.model.TOTALVI(adata, **self.model_kwargs(config))

    def dummy_adata(self, meta: dict[str, Any], config: dict[str, Any]) -> AnnData:
        setup = self.setup_kwargs(meta, config)
        adata = make_dummy_adata(
            meta["genes"], meta["batch_labels"],
            batch_key=setup["batch_key"], counts_layer=setup["layer"],
        )
        adata.obsm[setup["protein_expression_obsm_key"]] = np.zeros(
            (adata.n_obs, int(meta["n_proteins"])), dtype=np.float32
        )
        return adata

    def train_kwargs(self, *, kl_weight: float | None, client_lr: float) -> dict[str, Any]:
        # TOTALVI.train passes its own n_epochs_kl_warmup / n_steps_kl_warmup / lr
        # to the training plan, overwriting whatever plan_kwargs carries, so those
        # three have to be train() arguments here.
        # train_size < 1.0: Lightning always sets up a validation loop and crashes
        # when val_dataloader() returns None, which is what train_size=1.0 gives.
        # The local split is unused — only the server evaluates.
        train_args: dict[str, Any] = {"train_size": 0.9}
        plan_kwargs: dict[str, Any] = {}
        if kl_weight is not None:
            train_args.update({"n_epochs_kl_warmup": 0, "n_steps_kl_warmup": 0})
            plan_kwargs.update({"max_kl_weight": kl_weight, "min_kl_weight": 0.0})
        if client_lr > 0:
            train_args["lr"] = client_lr
        if plan_kwargs:
            train_args["plan_kwargs"] = plan_kwargs
        return train_args


ARCHITECTURE = TotalviArchitecture()
