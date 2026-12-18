from __future__ import annotations

from logging import INFO
from typing import Any

import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from flwr.common.logger import log

from app.utils import (
    client_io,
    config_bool,
    config_float,
    gene_indices,
    recover_sums,
    server_io,
    valid_io,
)

# ============================================================
# Core (local) functions
# ============================================================


def scale_step_1(
    data: AnnData | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute additive gene-wise statistics for federated scaling.

    Returns gene-wise sum, sum of squares, and cell count.
    """
    X = data.X if isinstance(data, AnnData) else data

    gene_sum    = np.asarray(X.sum(axis=0)).ravel()
    gene_sum_sq = (
        np.asarray(X.power(2).sum(axis=0)).ravel()
        if hasattr(X, "power")
        else np.asarray((X ** 2).sum(axis=0)).ravel()
    )
    n_obs = float(X.shape[0])

    return gene_sum.astype(np.float64), gene_sum_sq.astype(np.float64), n_obs


def scale_step_2(
    gene_sum: np.ndarray,
    gene_sum_sq: np.ndarray,
    n_obs: int | float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute global mean and std from aggregated additive statistics.

    Std is clamped to 1 for zero-variance genes to avoid division by zero.
    """
    gene_sum    = np.asarray(gene_sum).ravel()
    gene_sum_sq = np.asarray(gene_sum_sq).ravel()
    n_obs       = float(n_obs)

    if n_obs <= 1:
        raise ValueError("Scaling requires at least two observations globally.")

    mean = gene_sum / n_obs
    var  = np.maximum((gene_sum_sq - n_obs * mean ** 2) / (n_obs - 1), 0)
    std  = np.sqrt(var)
    std[std == 0] = 1

    return mean.astype(np.float64), std.astype(np.float64)


# ============================================================
# Helpers
# ============================================================


def _check_gene_order(adata: AnnData, all_genes: list[str], source: str) -> None:
    """Fail unless the local columns are already in the federation gene order.

    Scaling is applied position by position, so a different local order would
    silently scale each gene with another gene's mean and std.  The gene
    selection steps always write this order, so a mismatch means the pipeline
    was assembled wrongly.
    """
    gene_indices(adata, all_genes, source=source)  # raises on missing genes
    if list(adata.var_names) != list(all_genes):
        raise ValueError(
            f"{source} does not follow the federation gene order "
            f"({adata.n_vars} local genes vs {len(all_genes)} in metadata.json); "
            "run a gene selection step (filter_genes / hvg) before scaling"
        )


def _scale_inplace(
    adata: AnnData,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    zero_center: bool,
    max_value: float | None,
) -> None:
    """Scale ``adata.X`` with the global mean/std, mirroring scanpy's scale()."""
    X = adata.X

    if zero_center:
        # Centring destroys sparsity anyway, so densify once and work in place.
        X = X.toarray() if sp.issparse(X) else np.asarray(X)
        X = X.astype(np.float32, copy=True) if X.dtype.kind in "iub" else X.copy()
        X -= mean
        X /= std
        if max_value is not None:
            np.clip(X, -max_value, max_value, out=X)
    elif sp.issparse(X):
        # Keep it sparse: dividing by std and clipping only touch stored values,
        # since all of them are positive and zeros stay zeros.
        X = X.tocsr().astype(np.float32) if X.dtype.kind in "iub" else X.tocsr().copy()
        X = X.multiply(1.0 / std).tocsr()
        if max_value is not None:
            X.data = np.minimum(X.data, max_value)
    else:
        X = np.asarray(X).astype(np.float32, copy=True)
        X /= std
        if max_value is not None:
            np.minimum(X, max_value, out=X)

    adata.X = X
    adata.var["mean"] = mean
    adata.var["std"] = std


# ============================================================
# Federated train / aggregate / evaluate
# ============================================================


def preprocessing_scale_client_train(
    config: dict[str, Any],
) -> list[np.ndarray]:
    """Compute local additive gene-wise statistics for federated scaling."""
    io = client_io(config)
    adata = io.read_input()
    _check_gene_order(adata, io.genes(), io.input_file)

    gene_sum, gene_sum_sq, n_obs = scale_step_1(adata)

    log(INFO, "[client] scale train — %d genes, %d cells", len(gene_sum), int(n_obs))

    return [gene_sum, gene_sum_sq, np.array([n_obs], dtype=np.float64)]


def preprocessing_scale_server_aggregate(
    config: dict[str, Any],
    arrays: list[np.ndarray],
    num_clients: int,
) -> np.ndarray:
    """
    Compute global mean and std from aggregated client statistics.

    Returns a (2, n_genes) array: row 0 = mean, row 1 = std.
    Persists mean and std into metadata.json on the server.
    """
    gene_sum, gene_sum_sq, n_obs_arr = recover_sums(arrays, num_clients)
    n_obs = float(n_obs_arr.ravel()[0])

    mean, std = scale_step_2(gene_sum=gene_sum, gene_sum_sq=gene_sum_sq, n_obs=n_obs)

    # Stored as lists — save_metadata converts numpy arrays automatically.
    server_io(config).save_meta({"scale_mean": mean, "scale_std": std})

    log(INFO, "[server] scale aggregate — %d genes, total %d cells", len(mean), int(n_obs))

    return np.vstack([mean, std])


def preprocessing_scale_client_evaluate(
    config: dict[str, Any],
    received: np.ndarray,
) -> str:
    """Apply global scaling parameters to local data and write the scaled AnnData.

    The validation file gets the same parameters — they come from the training
    data of the whole federation, so this leaks nothing into the evaluation.
    """
    io = client_io(config)
    all_genes = io.genes()

    received = np.asarray(received)
    if received.ndim != 2 or received.shape[0] != 2:
        raise ValueError(
            f"Expected scaling parameters with shape (2, n_genes), got {received.shape}."
        )
    mean, std = received[0].ravel(), received[1].ravel()

    if len(all_genes) != mean.shape[0]:
        raise ValueError(
            f"The federation has {len(all_genes)} genes but received scaling params "
            f"for {mean.shape[0]} genes."
        )

    zero_center = config_bool(config, "zero_center", True)
    max_value = config_float(config, "max_value")

    adata = io.read_input()
    _check_gene_order(adata, all_genes, io.input_file)
    _scale_inplace(adata, mean, std, zero_center=zero_center, max_value=max_value)
    output_path = io.write_output(adata)

    io.save_meta({"scale_mean": mean, "scale_std": std})

    vio = valid_io(config)
    if vio is not None:
        adata_valid = vio.read_input()
        _check_gene_order(adata_valid, all_genes, vio.input_file)
        _scale_inplace(adata_valid, mean, std, zero_center=zero_center, max_value=max_value)
        vio.write_output(adata_valid)

    log(INFO, "[client] scale evaluate — zero_center=%s, max_value=%s, saved to %s",
        zero_center, max_value, io.output_file)

    return str(output_path)
