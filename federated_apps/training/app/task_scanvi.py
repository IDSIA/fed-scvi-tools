"""scANVI — scVI plus semi-supervised cell type annotation."""

from __future__ import annotations

from typing import Any

import anndata
import pandas as pd
import scvi
from anndata import AnnData

from app.task_scvi import ScviArchitecture
from app.task_utils import as_categorical, make_dummy_adata, scvi_model_kwargs


def add_placeholder_row(adata: AnnData, labels_key: str, unlabeled_category: str,
                        categories: list[str]) -> AnnData:
    """Append one cell labelled *unlabeled_category*.

    Workaround, not a modelling choice: scvi-tools' SCANVI refuses to set up an
    AnnData in which no cell carries the unlabeled category, which is exactly
    the case for a fully labelled client.  Duplicating the last cell with that
    label is the least invasive way found to keep the run going; it adds one
    cell out of thousands.  Remove it if a future scvi-tools release allows an
    empty unlabeled set.
    """
    placeholder = adata[-1:].copy()
    placeholder.obs_names = [f"placeholder_cell_{adata.n_obs}"]
    placeholder.obs[labels_key] = pd.Categorical([unlabeled_category], categories=categories)

    out = anndata.concat([adata, placeholder], axis=0)
    out.obs[labels_key] = pd.Categorical(out.obs[labels_key].astype(str), categories=categories)
    if "counts" not in out.layers and "counts" in adata.layers:
        out.layers["counts"] = out.X.copy()
    return out


class ScanviArchitecture(ScviArchitecture):
    """Same data layout as scVI, plus a labels column and the unlabeled category."""

    name = "scanvi"
    required_metadata = ("genes", "batch_labels", "cell_types")

    def setup_kwargs(self, meta: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        return {
            **super().setup_kwargs(meta, config),
            "labels_key": config.get("labels_key") or "celltype",
            "unlabeled_category": config.get("unlabeled_category") or "unknown",
        }

    def cell_types(self, meta: dict[str, Any], config: dict[str, Any]) -> list[str]:
        """Federation-wide label set, always ending with the unlabeled category."""
        unlabeled = self.setup_kwargs(meta, config)["unlabeled_category"]
        cell_types = [str(c) for c in meta["cell_types"] if str(c) != unlabeled]
        return cell_types + [unlabeled]

    def create(self, adata: AnnData, meta: dict[str, Any], config: dict[str, Any], seed: int):
        scvi.settings.seed = seed
        setup = self.setup_kwargs(meta, config)
        labels_key, unlabeled = setup["labels_key"], setup["unlabeled_category"]
        categories = self.cell_types(meta, config)

        if labels_key not in adata.obs.columns:
            raise ValueError(f"labels_key {labels_key!r} not found in adata.obs")

        adata = adata.copy()
        as_categorical(adata, setup["batch_key"], meta["batch_labels"])
        as_categorical(adata, labels_key, categories)

        if unlabeled not in set(adata.obs[labels_key].astype(str)):
            adata = add_placeholder_row(adata, labels_key, unlabeled, categories)

        scvi.model.SCANVI.setup_anndata(adata, **setup)
        return scvi.model.SCANVI(adata, **scvi_model_kwargs(config))

    def dummy_adata(self, meta: dict[str, Any], config: dict[str, Any]) -> AnnData:
        setup = self.setup_kwargs(meta, config)
        categories = self.cell_types(meta, config)

        adata = make_dummy_adata(
            meta["genes"], meta["batch_labels"],
            batch_key=setup["batch_key"], counts_layer=setup["layer"],
            n_cells=max(3 * len(meta["batch_labels"]), 3 * len(categories)),
        )
        labels = [categories[i % len(categories)] for i in range(adata.n_obs)]
        labels[-1] = setup["unlabeled_category"]
        adata.obs[setup["labels_key"]] = pd.Categorical(labels, categories=categories)
        return adata


ARCHITECTURE = ScanviArchitecture()
