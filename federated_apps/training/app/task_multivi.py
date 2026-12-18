"""MultiVI — joint model of gene expression and chromatin accessibility (10x Multiome).

MultiVI also integrates cells measured in a single modality with cells measured
in both, which is the interesting federated case: a client that only has RNA and
one that has paired RNA+ATAC optimise different terms of the same objective.
The model decides per cell which modalities are present by looking at whether
that modality's counts are all zero (``mask_expr`` / ``mask_acc`` in MULTIVAE),
so the mosaic structure lives in the data, not in a label.

Data layout: one AnnData whose ``var`` holds the RNA features **first** and the
ATAC regions after them (what ``scvi.data.organize_multiome_anndatas`` produces);
metadata.json carries the split as ``n_rna_genes`` / ``n_atac_regions``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scvi
from anndata import AnnData

from app.architecture import Architecture
from app.task_utils import as_categorical, config_bool, config_float, config_int, make_dummy_adata

# What scvi.data.organize_multiome_anndatas writes into obs["modality"]; fixed, so
# every client encodes them the same way without needing a list in metadata.json.
MODALITIES = ["paired", "expression", "accessibility"]


class MultiviArchitecture(Architecture):
    name = "multivi"
    required_metadata = ("genes", "batch_labels", "n_rna_genes", "n_atac_regions")

    # ------------------------------------------------------------------
    # Data setup
    # ------------------------------------------------------------------

    def setup_kwargs(self, meta: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "batch_key": config.get("batch_key") or "batch",
            "layer": config.get("counts_layer") or "counts",
        }

        # Mosaic runs: which modalities a cell carries is a covariate of its own,
        # on top of the site/donor batch.
        modality_key = str(config.get("modality_key") or "")
        if modality_key:
            kwargs["categorical_covariate_keys"] = [modality_key]

        # Trimodal (RNA + ATAC + protein) is supported by the same model
        protein_key = str(config.get("protein_obsm_key") or "")
        if protein_key and meta.get("n_proteins"):
            kwargs["protein_expression_obsm_key"] = protein_key

        return kwargs

    def feature_split(self, meta: dict[str, Any]) -> tuple[int, int]:
        """(number of RNA features, number of ATAC features), RNA first in ``var``."""
        n_rna, n_atac = int(meta["n_rna_genes"]), int(meta["n_atac_regions"])
        if n_rna <= 0 or n_atac <= 0:
            raise ValueError(
                f"MultiVI needs both modalities: metadata.json says n_rna_genes={n_rna}, "
                f"n_atac_regions={n_atac}"
            )
        if n_rna + n_atac != len(meta["genes"]):
            raise ValueError(
                f"n_rna_genes + n_atac_regions = {n_rna + n_atac} but the federation has "
                f"{len(meta['genes'])} features — the two must describe the same var axis"
            )
        return n_rna, n_atac

    def model_kwargs(self, config: dict[str, Any]) -> dict[str, Any]:
        """Constructor arguments; 0 / empty means scvi-tools' own default."""
        arch: dict[str, Any] = {
            "use_layer_norm": config.get("use_layer_norm", "both"),
            "use_batch_norm": config.get("use_batch_norm", "none"),
            "encode_covariates": config_bool(config, "encode_covariates", True),
            "dropout_rate": config_float(config, "dropout_rate", 0.1),
        }

        n_latent = config_int(config, "n_latent", 0)
        if n_latent > 0:
            arch["n_latent"] = n_latent
        n_hidden = config_int(config, "n_hidden", 0)
        if n_hidden > 0:
            arch["n_hidden"] = n_hidden
        # As in TOTALVI, one depth setting drives both encoder and decoder
        n_layers = config_int(config, "n_layers", 0)
        if n_layers > 0:
            arch["n_layers_encoder"] = n_layers
            arch["n_layers_decoder"] = n_layers

        # MultiVI's own knobs: how the modalities are weighted against each other
        # and how their latent posteriors are pulled together on paired cells.
        for key, config_key in (("modality_weights", "modality_weights"),
                                ("modality_penalty", "modality_penalty"),
                                ("gene_likelihood", "gene_likelihood")):
            value = str(config.get(config_key) or "")
            if value:
                arch[key] = value

        return arch

    def create(self, adata: AnnData, meta: dict[str, Any], config: dict[str, Any], seed: int):
        scvi.settings.seed = seed
        setup = self.setup_kwargs(meta, config)
        n_rna, n_atac = self.feature_split(meta)

        if adata.n_vars != n_rna + n_atac:
            raise ValueError(
                f"adata has {adata.n_vars} features, metadata.json says {n_rna + n_atac}"
            )
        self._check_feature_order(adata, n_rna)

        as_categorical(adata, setup["batch_key"], meta["batch_labels"])
        for covariate in setup.get("categorical_covariate_keys", []):
            as_categorical(adata, covariate, MODALITIES)

        scvi.model.MULTIVI.setup_anndata(adata, **setup)
        return scvi.model.MULTIVI(
            adata, n_genes=n_rna, n_regions=n_atac, **self.model_kwargs(config)
        )

    @staticmethod
    def _check_feature_order(adata: AnnData, n_rna: int) -> None:
        """MultiVI slices ``X`` by position, so the RNA block has to come first.

        Checked against the ``feature_types`` column when the data carries one
        (the NeurIPS 2021 files do); otherwise we can only trust the counts.
        """
        if "feature_types" not in adata.var.columns:
            return
        types = adata.var["feature_types"].astype(str).to_numpy()
        rna_labels = {"GEX", "Gene Expression", "RNA"}
        if not set(types[:n_rna]) <= rna_labels or set(types[n_rna:]) & rna_labels:
            raise ValueError(
                "var must hold the RNA features first and the ATAC regions after them; "
                f"got {types[:3].tolist()}... at the start and {types[-3:].tolist()} at the end "
                "(scvi.data.organize_multiome_anndatas produces the right order)"
            )

    def dummy_adata(self, meta: dict[str, Any], config: dict[str, Any]) -> AnnData:
        setup = self.setup_kwargs(meta, config)
        n_rna, n_atac = self.feature_split(meta)

        adata = make_dummy_adata(
            meta["genes"], meta["batch_labels"],
            batch_key=setup["batch_key"], counts_layer=setup["layer"],
            n_cells=max(3 * len(meta["batch_labels"]), 3 * len(MODALITIES)),
        )
        adata.var["feature_types"] = ["GEX"] * n_rna + ["ATAC"] * n_atac

        for covariate in setup.get("categorical_covariate_keys", []):
            adata.obs[covariate] = [MODALITIES[i % len(MODALITIES)] for i in range(adata.n_obs)]

        if "protein_expression_obsm_key" in setup:
            adata.obsm[setup["protein_expression_obsm_key"]] = np.zeros(
                (adata.n_obs, int(meta["n_proteins"])), dtype=np.float32
            )

        # All-zero counts would mean "no modality present" for every cell, but the
        # server only ever uses this object for the parameter shapes: MULTIVI reads
        # nothing from the data at construction time (region factors start at zero
        # and there is no library-size initialisation).
        return adata

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_kwargs(self, *, kl_weight: float | None, client_lr: float) -> dict[str, Any]:
        # Like TOTALVI, MULTIVI.train builds its own plan_kwargs from its lr /
        # n_epochs_kl_warmup / n_steps_kl_warmup arguments and lets them overwrite
        # what the caller passed, so those three must be train() arguments.
        # train_size < 1.0 for the same reason as TOTALVI: Lightning always builds
        # a validation loop and crashes when val_dataloader() returns None.
        # save_best=True (the default) makes MULTIVI.train append a SaveBestState
        # callback that reloads the module's best-local-validation state when the
        # local epochs end. A federated client has to send back the end state of
        # its optimisation, not a rollback chosen on its own 10% split.
        train_args: dict[str, Any] = {"train_size": 0.9, "save_best": False}
        plan_kwargs: dict[str, Any] = {}
        if kl_weight is not None:
            train_args.update({"n_epochs_kl_warmup": 0, "n_steps_kl_warmup": 0})
            plan_kwargs.update({"max_kl_weight": kl_weight, "min_kl_weight": 0.0})
        if client_lr > 0:
            train_args["lr"] = client_lr
        if plan_kwargs:
            train_args["plan_kwargs"] = plan_kwargs
        return train_args


ARCHITECTURE = MultiviArchitecture()
