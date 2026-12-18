"""Federated gene filtering — scanpy's ``filter_genes`` over the whole federation."""

from __future__ import annotations

from logging import INFO
from typing import Any

import numpy as np
from anndata import AnnData
from flwr.common.logger import log

from app.utils import (
    client_io,
    config_int,
    mask_to_gene_list,
    recover_sums,
    server_io,
    subset_genes,
    valid_io,
)

# ============================================================
# Core (local) functions
# ============================================================

def filter_genes_step_1(
    data: AnnData | np.ndarray,
    *,
    min_counts: int | None = None,
    min_cells: int | None = None,
    max_counts: int | None = None,
    max_cells: int | None = None,
) -> np.ndarray:
    """
    Compute local additive gene-wise statistics.

    Returns the total counts per gene (count-based filtering)
    or the number of cells where each gene is expressed (cell-based filtering).
    """
    _validate_single_option(min_counts, min_cells, max_counts, max_cells)

    X = data.X if isinstance(data, AnnData) else data

    if min_counts is not None or max_counts is not None:
        number_per_gene = np.asarray(X.sum(axis=0)).ravel()
    else:
        number_per_gene = np.asarray((X > 0).sum(axis=0)).ravel()

    return number_per_gene.astype(np.float64)


def filter_genes_step_2(
    number_per_gene: np.ndarray,
    *,
    min_counts: int | None = None,
    min_cells: int | None = None,
    max_counts: int | None = None,
    max_cells: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the filtering threshold to aggregated gene-wise statistics.

    Returns a boolean mask (True = keep) and the aggregated number per gene.
    """
    _validate_single_option(min_counts, min_cells, max_counts, max_cells)

    number_per_gene = np.asarray(number_per_gene).ravel()

    min_number = min_counts if min_cells is None else min_cells
    max_number = max_counts if max_cells is None else max_cells

    if min_number is not None:
        gene_subset = number_per_gene >= min_number
    else:
        gene_subset = number_per_gene <= max_number

    return gene_subset, number_per_gene


def _validate_single_option(
    min_counts: int | None,
    min_cells: int | None,
    max_counts: int | None,
    max_cells: int | None,
) -> None:
    """Raise if not exactly one filtering option is provided."""
    n_given = sum(o is not None for o in [min_counts, min_cells, max_counts, max_cells])
    if n_given != 1:
        raise ValueError(
            "Provide exactly one of `min_counts`, `min_cells`, `max_counts`, `max_cells`."
        )


# ============================================================
# Helpers
# ============================================================

def _filter_genes_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    return {name: config_int(config, name)
            for name in ("min_counts", "min_cells", "max_counts", "max_cells")}


# ============================================================
# Federated train / aggregate / evaluate
# ============================================================

def preprocessing_filter_genes_client_train(
    config: dict[str, Any],
) -> list[np.ndarray]:
    """Compute local additive gene-wise statistics for federated gene filtering."""
    io = client_io(config)
    all_genes = io.genes()

    # Reordered to the federation gene order so that position i means the same
    # gene on every client once the statistics are summed.
    adata = subset_genes(
        io.read_input(), all_genes, np.ones(len(all_genes), dtype=bool), source=io.input_file
    )
    number_per_gene = filter_genes_step_1(adata, **_filter_genes_kwargs(config))

    log(INFO, "[client] filter_genes train — computed stats for %d genes", len(all_genes))
    return [number_per_gene.astype(np.float64)]


def preprocessing_filter_genes_server_aggregate(
    config: dict[str, Any],
    arrays: list[np.ndarray],
    num_clients: int,
) -> np.ndarray:
    """Compute the federated filter-genes mask from aggregated client statistics."""
    io = server_io(config)
    all_genes = io.genes()

    (number_per_gene,) = recover_sums(arrays, num_clients)

    gene_subset, _ = filter_genes_step_2(number_per_gene, **_filter_genes_kwargs(config))
    filter_mask = gene_subset.astype(np.int64)

    filtered_genes = mask_to_gene_list(all_genes, filter_mask)
    io.save_genes(filtered_genes)

    log(INFO, "[server] filter_genes aggregate — keeping %d / %d genes",
        len(filtered_genes), len(all_genes))
    return filter_mask


def preprocessing_filter_genes_client_evaluate(
    config: dict[str, Any],
    received: np.ndarray,
) -> list[str]:
    """Apply the global gene mask locally and write the filtered AnnData.

    The surviving genes keep the federation order, the same one the server
    stores in its own metadata.json — the two must not diverge, because every
    later step addresses genes by position in that list.
    """
    io = client_io(config)
    all_genes = io.genes()

    filter_mask = np.asarray(received).ravel().astype(bool)
    filtered_genes = mask_to_gene_list(all_genes, filter_mask)

    io.write_output(
        subset_genes(io.read_input(), all_genes, filter_mask, source=io.input_file)
    )
    io.save_genes(filtered_genes)

    vio = valid_io(config)
    if vio is not None:
        vio.write_output(
            subset_genes(vio.read_input(), all_genes, filter_mask, source=vio.input_file)
        )

    log(INFO, "[client] filter_genes evaluate — kept %d / %d genes, saved to %s",
        len(filtered_genes), len(all_genes), io.output_file)
    return filtered_genes
