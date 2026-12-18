"""HighVariance: federated highly variable gene identification."""

from __future__ import annotations

from logging import INFO
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from flwr.common.logger import log

from app.utils import (
    client_io,
    config_int,
    gene_indices,
    mask_to_gene_list,
    recover_sums,
    server_io,
    subset_genes,
    valid_io,
)

# ============================================================
# Core (local) functions
# ============================================================


def _expm1_matrix(
    adata: AnnData,
    all_genes: list[str],
    log1p_base: float | None = None,
) -> np.ndarray:
    """Dense gene-ordered matrix with the log1p normalization reversed.

    Like scanpy's HVG selection, this expects log-normalised values in ``X``.
    *log1p_base* is the base used by the log1p step (``None`` = natural log);
    the pipeline records it in metadata.json, because scanpy's own copy in
    ``uns["log1p"]`` has to be dropped before writing HDF5.
    """
    indices = gene_indices(adata, all_genes)
    X = adata.X[:, indices]

    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X).copy()

    if log1p_base is None:
        log1p_base = adata.uns.get("log1p", {}).get("base")
    if log1p_base is not None:
        X = X * np.log(float(log1p_base))
    return np.expm1(X)


def highly_variable_genes_step_1(
    adata: AnnData,
    all_genes: list[str],
    log1p_base: float | None = None,
) -> dict[str, Any]:
    """
    Compute sufficient statistics for federated HVG calculation.

    Returns sum, sum of squares, and cell count per gene,
    after reversing the log1p normalization.
    """
    X = _expm1_matrix(adata, all_genes, log1p_base)

    # float64 accumulation over a float32 matrix, like scanpy's _get_mean_var
    return {
        "sum":     X.sum(axis=0, dtype=np.float64).ravel(),
        "sum_sq":  (X ** 2).sum(axis=0, dtype=np.float64).ravel(),
        "n_cells": float(X.shape[0]),
    }


def highly_variable_genes_step_1_batched(
    adata: AnnData,
    all_genes: list[str],
    batch_key: str,
    batch_labels: list[str],
    log1p_base: float | None = None,
) -> dict[str, np.ndarray]:
    """Per-batch sufficient statistics, in the order of the federation's batch labels.

    Batches absent from this client contribute zeros, so every client returns
    arrays of the same shape and they can be summed across the federation.
    `n_expressing` reproduces scanpy's per-batch `filter_genes(min_cells=1)`.
    """
    if batch_key not in adata.obs.columns:
        raise ValueError(f"batch key '{batch_key}' not found in adata.obs")

    X = _expm1_matrix(adata, all_genes, log1p_base)
    labels = adata.obs[batch_key].astype(str).to_numpy()

    n_batches, n_genes = len(batch_labels), len(all_genes)
    sums = np.zeros((n_batches, n_genes), dtype=np.float64)
    sums_sq = np.zeros((n_batches, n_genes), dtype=np.float64)
    n_expressing = np.zeros((n_batches, n_genes), dtype=np.float64)
    n_cells = np.zeros(n_batches, dtype=np.float64)

    for i, batch in enumerate(batch_labels):
        rows = labels == str(batch)
        if not rows.any():
            continue
        Xb = X[rows]
        sums[i] = Xb.sum(axis=0, dtype=np.float64)
        sums_sq[i] = (Xb ** 2).sum(axis=0, dtype=np.float64)
        n_expressing[i] = (Xb > 0).sum(axis=0)
        n_cells[i] = Xb.shape[0]

    if n_cells.sum() == 0:
        raise ValueError(
            f"none of this client's cells fall in any of the federation's batches: "
            f"obs[{batch_key!r}] holds {sorted(set(labels))[:6]} while the metadata "
            f"lists batch_labels {list(batch_labels)[:6]}. The two are written by "
            f"different steps — harmonization collects batch_labels from its own "
            f"batch_col — so they disagree when the steps are pointed at different "
            f"columns."
        )

    return {"sums": sums, "sums_sq": sums_sq, "n_expressing": n_expressing, "n_cells": n_cells}


def highly_variable_genes_step_2(
    gene_sum: np.ndarray,
    gene_sum_sq: np.ndarray,
    n_cells: int,
    gene_names: list[str],
    n_top_genes: int = 2000,
    n_bins: int = 20,
    flavor: str = "seurat",
) -> pd.DataFrame:
    """
    Select highly variable genes from aggregated sufficient statistics.

    Replicates the logic of scanpy.pp.highly_variable_genes.
    Returns a DataFrame with HVG annotations indexed by gene name.
    """
    gene_mean = gene_sum / n_cells
    global_var = (gene_sum_sq - n_cells * gene_mean ** 2) / (n_cells - 1)
    global_var = np.maximum(global_var, 0)

    mean = gene_mean.copy()
    mean[mean == 0] = 1e-12
    dispersion = global_var / mean

    if flavor == "seurat":
        dispersion[dispersion == 0] = np.nan
        dispersion = np.log(dispersion)
        mean = np.log1p(mean)

    df = pd.DataFrame({"means": mean, "dispersions": dispersion}, index=gene_names)

    if flavor == "seurat":
        df["mean_bin"] = pd.cut(df["means"], bins=n_bins)
    elif flavor == "cell_ranger":
        bins = np.r_[-np.inf, np.percentile(df["means"], np.arange(10, 105, 5)), np.inf]
        df["mean_bin"] = pd.cut(df["means"], bins=bins)

    disp_grouped = df.groupby("mean_bin", observed=True)["dispersions"]

    if flavor == "seurat":
        disp_bin_stats = disp_grouped.agg(avg="mean", dev="std")
        one_gene_per_bin = disp_bin_stats["dev"].isnull()
        disp_bin_stats.loc[one_gene_per_bin, "dev"] = disp_bin_stats.loc[one_gene_per_bin, "avg"]
        disp_bin_stats.loc[one_gene_per_bin, "avg"] = 0
    elif flavor == "cell_ranger":
        from statsmodels.robust import mad
        disp_bin_stats = disp_grouped.agg(avg="median", dev=mad)

    disp_stats = disp_bin_stats.loc[df["mean_bin"]].set_index(df.index)
    df["dispersions_norm"] = (df["dispersions"] - disp_stats["avg"]) / disp_stats["dev"]

    dispersion_norm = np.nan_to_num(df["dispersions_norm"].values.copy(), nan=-np.inf)

    if n_top_genes is not None and n_top_genes < len(gene_names):
        threshold = np.sort(dispersion_norm)[::-1][n_top_genes - 1]
        df["highly_variable"] = dispersion_norm >= threshold
    else:
        df["highly_variable"] = True

    return df


def highly_variable_genes_step_2_batched(
    sums: np.ndarray,
    sums_sq: np.ndarray,
    n_expressing: np.ndarray,
    n_cells: np.ndarray,
    gene_names: list[str],
    n_top_genes: int = 2000,
    n_bins: int = 20,
    flavor: str = "seurat",
) -> pd.DataFrame:
    """Batch-aware HVG selection from per-batch statistics.

    Mirrors scanpy's `highly_variable_genes(..., batch_key=...)`: run the single
    batch procedure per batch (on the genes expressed in that batch, zeros for
    the others), average the statistics over batches, count in how many batches
    each gene was selected, and take the top genes ranked by that count and then
    by normalised dispersion.
    """
    columns = ["means", "dispersions", "dispersions_norm", "highly_variable"]
    frames = []

    for b in range(len(n_cells)):
        if n_cells[b] < 2:  # variance needs at least two cells
            continue
        present = n_expressing[b] >= 1
        present_genes = [g for g, keep in zip(gene_names, present) if keep]
        df_b = highly_variable_genes_step_2(
            sums[b][present], sums_sq[b][present], n_cells[b], present_genes,
            n_top_genes=n_top_genes, n_bins=n_bins, flavor=flavor,
        )[columns]
        df_b["highly_variable"] = df_b["highly_variable"].astype(int)

        absent_genes = [g for g, keep in zip(gene_names, present) if not keep]
        if absent_genes:
            df_b = pd.concat([df_b, pd.DataFrame(0.0, index=absent_genes, columns=columns)])
        frames.append(df_b)

    if not frames:
        raise ValueError("no batch has at least two cells — cannot compute HVGs")

    df = pd.concat(frames).groupby(level=0).agg({
        "means": "mean", "dispersions": "mean", "dispersions_norm": "mean", "highly_variable": "sum",
    }).reindex(gene_names)
    df["highly_variable_nbatches"] = df["highly_variable"]

    ranked = df.sort_values(
        ["highly_variable_nbatches", "dispersions_norm"], ascending=False, na_position="last"
    )
    df["highly_variable"] = df.index.isin(ranked.index[:n_top_genes])
    return df


# ============================================================
# Federated train / aggregate / evaluate
# ============================================================


def _hvg_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Selection parameters, shared by the pooled and the batch-aware path."""
    return {
        "n_top_genes": config_int(config, "n_top_genes", 2000),
        "n_bins": config_int(config, "hvg_n_bins", 20),
        "flavor": str(config.get("hvg_flavor", "seurat")),
    }


def preprocessing_hvg_client_train(
    config: dict[str, Any],
) -> list[np.ndarray]:
    """Compute local gene-wise statistics for federated HVG selection."""
    io = client_io(config)
    meta = io.load_meta()
    all_genes: list[str] = meta["genes"]
    log1p_base = meta.get("log1p_base")

    adata = io.read_input()
    batch_key = str(config.get("hvg_batch_key", "") or "")

    if batch_key:
        batch_labels = meta["batch_labels"]
        stats = highly_variable_genes_step_1_batched(
            adata, all_genes, batch_key, batch_labels, log1p_base
        )
        log(INFO, "[client] hvg train — batch-aware stats for %d genes, %d batches, %d cells",
            len(all_genes), len(batch_labels), int(stats["n_cells"].sum()))
        return [stats["sums"], stats["sums_sq"], stats["n_expressing"], stats["n_cells"]]

    stats = highly_variable_genes_step_1(adata, all_genes, log1p_base)

    log(INFO, "[client] hvg train — computed stats for %d genes, %d cells",
        len(all_genes), int(stats["n_cells"]))

    return [
        stats["sum"],
        stats["sum_sq"],
        np.array([stats["n_cells"]], dtype=np.float64),
    ]


def preprocessing_hvg_server_aggregate(
    config: dict[str, Any],
    arrays: list[np.ndarray],
    num_clients: int,
) -> np.ndarray:
    """Compute the federated HVG mask from aggregated client statistics."""
    io = server_io(config)
    all_genes = io.genes()

    kwargs = _hvg_kwargs(config)
    batch_key = str(config.get("hvg_batch_key", "") or "")

    if batch_key:
        sums, sums_sq, n_expressing, n_cells_per_batch = recover_sums(arrays, num_clients)
        df = highly_variable_genes_step_2_batched(
            sums, sums_sq, n_expressing, n_cells_per_batch, all_genes, **kwargs
        )
        log(INFO, "[server] hvg aggregate — batch-aware over %d batches, %d cells",
            int((n_cells_per_batch >= 2).sum()), int(n_cells_per_batch.sum()))
    else:
        gene_sum, gene_sum_sq, n_cells_arr = recover_sums(arrays, num_clients)
        n_cells = float(n_cells_arr.ravel()[0])

        df = highly_variable_genes_step_2(gene_sum, gene_sum_sq, n_cells, all_genes, **kwargs)

    hvg_mask  = df["highly_variable"].astype(np.int64).to_numpy()
    hvg_genes = df.index[df["highly_variable"]].tolist()

    io.save_genes(hvg_genes)

    log(INFO, "[server] hvg aggregate — selected %d / %d HVGs", len(hvg_genes), len(all_genes))
    return hvg_mask


def preprocessing_hvg_client_evaluate(
    config: dict[str, Any],
    received: np.ndarray,
) -> list[str]:
    """Apply the global HVG mask locally and write the filtered AnnData."""
    io = client_io(config)
    all_genes = io.genes()

    hvg_mask  = np.asarray(received).ravel().astype(bool)
    hvg_genes = mask_to_gene_list(all_genes, hvg_mask)

    adata = subset_genes(io.read_input(), all_genes, hvg_mask, source=io.input_file)

    # scVI/scANVI train on raw counts, which the gene selection steps never produce
    if "counts" not in adata.layers:
        log(INFO, "[client] hvg evaluate — WARNING: no 'counts' layer in %s; scVI/scANVI "
            "needs one (add a normalize_total step, or ship counts with the input)",
            io.input_file)

    io.write_output(adata)
    io.save_genes(hvg_genes)

    vio = valid_io(config)
    if vio is not None:
        vio.write_output(
            subset_genes(vio.read_input(), all_genes, hvg_mask, source=vio.input_file)
        )

    log(INFO, "[client] hvg evaluate — kept %d / %d HVGs, layers=%s, saved to %s",
        len(hvg_genes), len(all_genes), list(adata.layers.keys()), io.output_file)

    return hvg_genes
