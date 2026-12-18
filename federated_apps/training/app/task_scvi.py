"""scVI — single-modality variational inference over gene counts."""

from __future__ import annotations

from typing import Any

import scvi
from anndata import AnnData

from app.architecture import Architecture
from app.task_utils import as_categorical, make_dummy_adata, scvi_model_kwargs


class ScviArchitecture(Architecture):
    name = "scvi"
    required_metadata = ("genes", "batch_labels")

    def setup_kwargs(self, meta: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        return {
            "batch_key": config.get("batch_key") or "tech",
            "layer": config.get("counts_layer") or "counts",
        }

    def create(self, adata: AnnData, meta: dict[str, Any], config: dict[str, Any], seed: int):
        scvi.settings.seed = seed
        setup = self.setup_kwargs(meta, config)

        # Every client must see the same batch categories in the same order, or
        # the one-hot encodings — and therefore the weights — would not line up.
        as_categorical(adata, setup["batch_key"], meta["batch_labels"])

        scvi.model.SCVI.setup_anndata(adata, **setup)
        return scvi.model.SCVI(adata, **scvi_model_kwargs(config))

    def dummy_adata(self, meta: dict[str, Any], config: dict[str, Any]) -> AnnData:
        setup = self.setup_kwargs(meta, config)
        return make_dummy_adata(
            meta["genes"], meta["batch_labels"],
            batch_key=setup["batch_key"], counts_layer=setup["layer"],
        )


ARCHITECTURE = ScviArchitecture()
