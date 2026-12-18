import json
from pathlib import Path

import torch
torch.set_float32_matmul_precision("high")

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scvi

# Protocol constants — must match the federated pipeline
BATCH_KEY     = "batch"    # prepare_data.py writes it: one client, one batch
LABELS_KEY    = "level_1"  # the cell-type annotation every metric uses
LAYER         = "counts"
UNLABELED_CAT = "unknown"
N_HVG         = 2000
ARCH_FIXED    = dict(use_layer_norm="both", use_batch_norm="none", encode_covariates=True)


def concat_raw_centralised(scenario_dir: str, save_dir: str, n_clients: int = 4):
    """Concatenate raw client data and save to save_dir/raw/.

    No preprocessing — just reads train.h5ad / valid.h5ad from each client
    and merges them into a single file per split. Called by step1.
    """
    scenario_path = Path(scenario_dir)
    raw_path      = Path(save_dir) / "raw"
    raw_path.mkdir(parents=True, exist_ok=True)

    train_parts, valid_parts = [], []
    for i in range(n_clients):
        client_dir = scenario_path / f"data_client_{i}"
        train_parts.append(anndata.read_h5ad(client_dir / "train.h5ad"))
        valid_parts.append(anndata.read_h5ad(client_dir / "valid.h5ad"))

    adata_train = anndata.concat(train_parts, axis=0)
    adata_valid = anndata.concat(valid_parts, axis=0)
    print(f"[concat] {adata_train.n_obs} train / {adata_valid.n_obs} valid cells → {raw_path}")

    adata_train.write(raw_path / "train.h5ad")
    adata_valid.write(raw_path / "valid.h5ad")


def preprocess_centralised(save_dir: str, n_hvg: int = N_HVG):
    """Preprocess centrally concatenated data and overwrite save_dir/train|valid.h5ad.

    Mirrors the federated pipeline (harmonisation + HVG) and the scvi-tools
    scArches tutorial on this dataset: X already holds log-normalised values and
    the counts layer the raw counts, so the only step is batch-aware HVG
    selection on the training set. The counts layer is left untouched — it is
    what scVI/scANVI train on, and rebuilding it from X would store normalised
    values instead of counts.
    """
    save_path = Path(save_dir)
    raw_path  = save_path / "raw"

    adata_train = anndata.read_h5ad(raw_path / "train.h5ad")
    adata_valid = anndata.read_h5ad(raw_path / "valid.h5ad")
    print(f"[preprocess] raw: {adata_train.n_obs} train / {adata_valid.n_obs} valid cells")

    # Over train AND valid, so a category present only in the validation set is
    # not turned into NaN (the pancreas fix of 2026-10-02).
    all_batches = sorted(set(adata_train.obs[BATCH_KEY].astype(str))
                         | set(adata_valid.obs[BATCH_KEY].astype(str)))
    has_labels  = LABELS_KEY in adata_train.obs
    all_labels  = (sorted(set(adata_train.obs[LABELS_KEY].astype(str))
                          | set(adata_valid.obs[LABELS_KEY].astype(str))) if has_labels else [])

    for adata in [adata_train, adata_valid]:
        if LAYER not in adata.layers:
            raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
            adata.layers[LAYER] = np.round(raw).astype(np.float32)

    # This dataset is raw counts in X, so it has to be normalised and logged before
    # genes can be selected — the same two steps the federated chain runs, in the
    # same order (utils_preprocess.PIPELINE). layers["counts"] stays raw, which is
    # what scvi-tools trains on.
    for adata in [adata_train, adata_valid]:
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)

    # Batch-aware HVG selection on train only
    sc.pp.highly_variable_genes(adata_train, n_top_genes=n_hvg, batch_key=BATCH_KEY)
    # sorted, like the harmonized gene list the federated arm produces, so that both
    # arms end up with the same genes in the same order
    hvg_list    = sorted(adata_train.var_names[adata_train.var["highly_variable"]].tolist())
    adata_train = adata_train[:, hvg_list].copy()
    adata_valid = adata_valid[:, hvg_list].copy()
    print(f"[preprocess] after filter: {adata_train.n_obs} train / {adata_valid.n_obs} valid, {len(hvg_list)} HVGs")

    for adata in [adata_train, adata_valid]:
        adata.obs[BATCH_KEY]  = pd.Categorical(adata.obs[BATCH_KEY].astype(str),  categories=all_batches)
        if has_labels:
            adata.obs[LABELS_KEY] = pd.Categorical(adata.obs[LABELS_KEY].astype(str), categories=all_labels)

    adata_train.write(save_path / "train.h5ad")
    adata_valid.write(save_path / "valid.h5ad")
    print(f"[preprocess] saved to {save_path}")


def load_centralised(save_dir: str):
    """Load centrally preprocessed data; return scVI/scANVI-ready AnnData objects."""
    save_path   = Path(save_dir)
    adata_train = anndata.read_h5ad(save_path / "train.h5ad")
    adata_valid = anndata.read_h5ad(save_path / "valid.h5ad")

    batch_list     = sorted(set(adata_train.obs[BATCH_KEY].astype(str))
                            | set(adata_valid.obs[BATCH_KEY].astype(str)))
    has_labels     = LABELS_KEY in adata_train.obs
    cell_types     = (sorted(set(adata_train.obs[LABELS_KEY].astype(str))
                             | set(adata_valid.obs[LABELS_KEY].astype(str))) if has_labels else [])
    all_cell_types = cell_types + [UNLABELED_CAT]
    hvg_list       = adata_train.var_names.tolist()

    n_train   = adata_train.n_obs
    adata_all = anndata.concat([adata_train, adata_valid], axis=0)
    adata_all.obs[BATCH_KEY] = pd.Categorical(
        adata_all.obs[BATCH_KEY].astype(str), categories=batch_list
    )
    adata_all.layers[LAYER] = np.round(adata_all.layers[LAYER]).astype(np.float32)
    train_frac = n_train / adata_all.n_obs

    if not has_labels:            # scANVI is a cell-type model: nothing to build
        return adata_all, None, train_frac, hvg_list

    _placeholder = adata_all[-1:].copy()
    _placeholder.obs_names = ["placeholder_unknown"]
    _placeholder.obs[LABELS_KEY] = UNLABELED_CAT
    adata_scanvi = anndata.concat([adata_all, _placeholder], axis=0)
    adata_scanvi.obs[LABELS_KEY] = pd.Categorical(
        adata_scanvi.obs[LABELS_KEY].astype(str), categories=all_cell_types
    )
    adata_scanvi.obs[BATCH_KEY] = pd.Categorical(
        adata_scanvi.obs[BATCH_KEY].astype(str), categories=batch_list
    )

    return adata_all, adata_scanvi, train_frac, hvg_list


def check_hvg_consistency(scenario_dir: str, centr_dir: str, split_name: str = "") -> bool | None:
    """Compare HVG gene sets between centralized and federated preprocessing.

    Returns True if identical, False if they differ (prints details), None if data is missing.
    Federated genes are read from data_client_0/train_preprocessed.h5ad.
    """
    tag        = f"[{split_name}] " if split_name else ""
    centr_path = Path(centr_dir) / "train.h5ad"
    fed_path   = Path(scenario_dir) / "data_client_0" / "train_preprocessed.h5ad"

    if not centr_path.exists():
        print(f"{tag}HVG check SKIP — {centr_path} not found")
        return None
    if not fed_path.exists():
        print(f"{tag}HVG check SKIP — {fed_path} not found")
        return None

    centr_genes = set(anndata.read_h5ad(centr_path).var_names.tolist())
    fed_genes   = set(anndata.read_h5ad(fed_path).var_names.tolist())

    if centr_genes == fed_genes:
        print(f"{tag}HVG check OK — {len(centr_genes)} genes identical (centralized == federated)")
        return True

    shared     = centr_genes & fed_genes
    only_centr = centr_genes - fed_genes
    only_fed   = fed_genes   - centr_genes
    n_total    = max(len(centr_genes), len(fed_genes))
    print(
        f"{tag}HVG check WARN — {len(shared)}/{n_total} shared"
        f"  |  only centralized: {len(only_centr)}"
        f"  |  only federated: {len(only_fed)}"
    )
    return False


def train_scvi(adata_all, arch: dict, train_frac: float, max_epochs: int,
               patience: int, min_epochs: int = 1, seed: int = 42):
    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(adata_all, batch_key=BATCH_KEY, layer=LAYER)
    model = scvi.model.SCVI(adata_all, **arch)
    model.train(
        max_epochs=max_epochs,
        train_size=train_frac,
        # adata_all is train then valid: without shuffling the fraction is exactly
        # the train file and the rest exactly the valid file. Shuffled, scvi-tools
        # redraws the split and the baseline validates on a random mix.
        shuffle_set_split=False,
        early_stopping=True,
        early_stopping_patience=patience,
        early_stopping_monitor="elbo_validation",
        datasplitter_kwargs={"num_workers": 4},
        min_epochs=min_epochs,
    )
    return model


def train_scanvi_scratch(adata_scanvi, arch: dict, train_frac: float, max_epochs: int,
                          patience: int, min_epochs: int = 1, seed: int = 42):
    scvi.settings.seed = seed
    scvi.model.SCANVI.setup_anndata(
        adata_scanvi, batch_key=BATCH_KEY, layer=LAYER,
        labels_key=LABELS_KEY, unlabeled_category=UNLABELED_CAT,
    )
    model = scvi.model.SCANVI(adata_scanvi, **arch)
    model.train(
        max_epochs=max_epochs,
        train_size=train_frac,
        # adata_all is train then valid: without shuffling the fraction is exactly
        # the train file and the rest exactly the valid file. Shuffled, scvi-tools
        # redraws the split and the baseline validates on a random mix.
        shuffle_set_split=False,
        early_stopping=True,
        early_stopping_patience=patience,
        early_stopping_monitor="elbo_validation",
        datasplitter_kwargs={"num_workers": 4},
        min_epochs=min_epochs,
    )
    return model


def save_model(model, model_path: str, history_path: str):
    model.save(model_path, overwrite=True, save_anndata=True)
    history = {
        "elbo_train":      model.history["elbo_train"]["elbo_train"].tolist(),
        "elbo_validation": model.history["elbo_validation"]["elbo_validation"].tolist(),
    }
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[INFO] Saved to {model_path}")
