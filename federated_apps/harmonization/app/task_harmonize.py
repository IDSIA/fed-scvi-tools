"""Federated gene harmonization — align gene sets across clients before preprocessing."""

from __future__ import annotations

import json
from collections import Counter
from logging import INFO, WARNING
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from flwr.common.logger import log

from app.utils import config_float, save_json, valid_io

# ---------------------------------------------------------------------------
# Encoding helpers: arbitrary JSON-serialisable objects ↔ uint8 arrays
#
# ArrayRecord only carries np.ndarray, so we pack JSON-encoded payloads into
# a 1-D uint8 byte array (UTF-8).  This is used for both gene lists and the
# categorical metadata dict, keeping all message payloads as ArrayRecord —
# exactly like the preprocessing app — with no change to the communication
# layer.
# ---------------------------------------------------------------------------

METADATA_SCHEMA_VERSION = "1.0"


def to_array(obj: Any) -> np.ndarray:
    """Encode any JSON-serialisable object as a 1-D uint8 numpy array."""
    return np.frombuffer(json.dumps(obj).encode("utf-8"), dtype=np.uint8)


def from_array(arr: np.ndarray) -> Any:
    """Decode a 1-D uint8 numpy array back to the original Python object."""
    return json.loads(np.asarray(arr).astype(np.uint8).tobytes().decode("utf-8"))


# ---------------------------------------------------------------------------
# Core harmonization logic (pure functions, no I/O)
# ---------------------------------------------------------------------------


def harmonize_intersection(gene_sets: list[set[str]]) -> list[str]:
    """Return the sorted intersection of all gene sets."""
    if not gene_sets:
        raise ValueError("gene_sets is empty")
    result = set.intersection(*gene_sets)
    return sorted(result)


def harmonize_union_zeros(gene_sets: list[set[str]]) -> list[str]:
    """Return the sorted union of all gene sets.

    Clients that do not have a gene will receive a column of zeros after
    harmonization.  This is intentional and mirrors the 'zero = not measured'
    convention used in multi-modal / multi-panel single-cell studies.
    """
    if not gene_sets:
        raise ValueError("gene_sets is empty")
    result = set.union(*gene_sets)
    return sorted(result)


def harmonize_union_threshold(
    gene_sets: list[set[str]],
    min_clients_fraction: float = 0.8,
) -> list[str]:
    """Return genes present in at least ``min_clients_fraction`` of clients.

    This is a soft intersection: genes that are missing only in a minority of
    clients are retained, while truly rare genes are dropped.  Clients that
    lack a retained gene receive zeros (same as union_zeros).

    Parameters
    ----------
    gene_sets:
        One set of gene names per client.
    min_clients_fraction:
        Fraction of clients that must have a gene for it to be retained.
        0.0 → full union; 1.0 → strict intersection.
    """
    if not gene_sets:
        raise ValueError("gene_sets is empty")
    if not 0.0 <= min_clients_fraction <= 1.0:
        raise ValueError("min_clients_fraction must be in [0, 1]")

    n_clients = len(gene_sets)
    min_count = max(1, int(np.ceil(min_clients_fraction * n_clients)))

    counts = Counter(gene for gs in gene_sets for gene in gs)
    result = {gene for gene, cnt in counts.items() if cnt >= min_count}
    return sorted(result)


# Strategy dispatch
_STRATEGIES = {
    "intersection": harmonize_intersection,
    "union_zeros": harmonize_union_zeros,
    "union_threshold": harmonize_union_threshold,
}


# ---------------------------------------------------------------------------
# Categorical metadata helpers
# ---------------------------------------------------------------------------


def collect_local_categorical_metadata(
    adata: AnnData,
    config: dict[str, Any],
    partition_id: int | str,
) -> dict[str, Any]:
    """Extract local categorical metadata from *adata* for federation.

    Collects:
    - ``cell_types``: unique values of the obs column named by ``cell_type_col``.
      Set it to ``""`` for a dataset without cell-type annotation; the list is
      then empty.
    - ``batch_labels``: unique values of the obs column named by ``batch_col``.
      A client may hold several batches.  Set it to ``""`` to label each client
      with its ``partition_id`` instead, for a dataset whose batch is simply the
      client.

    A column that is *named* but absent is an error, not a fallback: the metadata
    would otherwise disagree with the data, and the failure would surface several
    steps later somewhere else (the HVG step matching zero cells, say).

    Returns a plain dict suitable for JSON serialisation.
    """
    cell_type_col: str = config.get("cell_type_col", "cell_type")
    batch_col: str = config.get("batch_col", "batch")

    missing = [name for name in (cell_type_col, batch_col)
               if name and name not in adata.obs.columns]
    if missing:
        raise ValueError(
            f"obs column(s) {missing} not found on client {partition_id}; the data has "
            f"{sorted(adata.obs.columns)}. Set cell_type_col / batch_col in the run "
            f"config to the columns this dataset actually uses, or to \"\" to say the "
            f"dataset has no such column."
        )

    # --- cell types ---
    if cell_type_col:
        cell_types = sorted(adata.obs[cell_type_col].dropna().astype(str).unique().tolist())
    else:
        cell_types = []
        log(INFO, "[client] harmonize — cell_type_col is empty; cell_types will be empty")

    # --- batch labels ---
    if batch_col:
        unique_batches = sorted(adata.obs[batch_col].dropna().astype(str).unique().tolist())
        log(
            INFO,
            "[client] harmonize — obs column %r has %d unique values: %s",
            batch_col, len(unique_batches), unique_batches,
        )
    else:
        unique_batches = [str(partition_id)]
        log(
            INFO,
            "[client] harmonize — batch_col is empty; labelling this client with "
            "partition_id=%r", str(partition_id),
        )

    return {
        "cell_types": cell_types,
        "batch_labels": unique_batches,
    }


def aggregate_categorical_metadata(
    per_client_meta: list[dict[str, Any]],
    harmonized_genes: list[str],
    config: dict[str, Any],
    num_clients: int,
) -> dict[str, Any]:
    """Build the global metadata dict from per-client categorical payloads.

    Cell types and batch labels are aggregated as the union of all unique
    values across clients.  The result is the canonical ``metadata.json``
    written to the server folder and broadcast to every client.
    """
    all_cell_types: set[str] = set()
    all_batch_labels: set[str] = set()

    for meta in per_client_meta:
        all_cell_types.update(meta.get("cell_types", []))
        all_batch_labels.update(meta.get("batch_labels", []))

    return {
        "schema_version": METADATA_SCHEMA_VERSION,
        "harmonization_strategy": config.get("harmonization_strategy", "intersection"),
        "n_clients": num_clients,
        "genes": harmonized_genes,
        "n_genes": len(harmonized_genes),
        "cell_types": sorted(all_cell_types),
        "n_cell_types": len(all_cell_types),
        "batch_labels": sorted(all_batch_labels),
        "n_batches": len(all_batch_labels),
        # Convenience keys for model initialisation
        "cell_type_col": config.get("cell_type_col", "cell_type"),
        "batch_col": config.get("batch_col", "batch"),
    }


# ---------------------------------------------------------------------------
# AnnData reindexing
# ---------------------------------------------------------------------------


def reindex_adata(
    adata: AnnData,
    target_genes: list[str],
) -> AnnData:
    """Reindex *adata* to *target_genes*, zero-filling any missing genes.

    Genes in *target_genes* that are absent from *adata.var_names* receive a
    column of zeros in ``adata.X`` and in every layer, and the corresponding
    ``var`` row is filled with NaN / NA.  Genes present in *adata* but not in
    *target_genes* are dropped.

    Everything that is not gene-indexed is carried over untouched (``obs``,
    ``obsm``, ``obsp``, ``uns``); ``varm`` follows the new gene order.
    ``adata.raw`` lives in the pre-harmonization gene space and is dropped, with
    a warning, rather than silently kept out of sync.

    Parameters
    ----------
    adata:
        Input AnnData object.
    target_genes:
        Ordered list of gene names after harmonization.

    Returns
    -------
    AnnData
        New AnnData object aligned to *target_genes*.
    """
    if not adata.var_names.is_unique:
        raise ValueError("adata.var_names contains duplicates — cannot reindex genes")

    n_source = adata.n_vars
    n_target = len(target_genes)

    # Position in target_genes → position in adata (or -1 when absent)
    gene_to_idx = {g: i for i, g in enumerate(adata.var_names)}
    target_idx = np.array([gene_to_idx.get(g, -1) for g in target_genes], dtype=np.intp)
    present = target_idx >= 0

    def _selection(dtype: np.dtype) -> sp.csr_matrix:
        """(n_source, n_target) 0/1 matrix mapping source genes to target slots."""
        rows = target_idx[present]
        cols = np.flatnonzero(present)
        return sp.csr_matrix(
            (np.ones(cols.size, dtype=dtype), (rows, cols)),
            shape=(n_source, n_target),
            dtype=dtype,
        )

    def _reindex_columns(X: Any) -> Any:
        """Reindex a dense or sparse matrix along the gene axis (axis=1)."""
        if sp.issparse(X):
            dtype = X.dtype if np.issubdtype(X.dtype, np.floating) else np.float32
            return (X.astype(dtype) @ _selection(dtype)).tocsr()
        X_dense = np.asarray(X)
        out = np.zeros((X_dense.shape[0], n_target), dtype=X_dense.dtype)
        out[:, present] = X_dense[:, target_idx[present]]
        return out

    def _reindex_rows(M: Any) -> Any:
        """Reindex a varm entry along the gene axis (axis=0)."""
        if sp.issparse(M):
            dtype = M.dtype if np.issubdtype(M.dtype, np.floating) else np.float32
            return (_selection(dtype).T.tocsr() @ M.astype(dtype)).tocsr()
        M_dense = np.asarray(M)
        out = np.zeros((n_target,) + M_dense.shape[1:], dtype=M_dense.dtype)
        out[present] = M_dense[target_idx[present]]
        return out

    # pandas' reindex does the right thing per column: it keeps dtypes where it
    # can and fills absent genes with NaN / NA instead of a made-up value.
    new_var = adata.var.reindex(target_genes)
    new_var.index.name = adata.var.index.name or "gene_ids"

    new_adata = AnnData(
        X=_reindex_columns(adata.X),
        obs=adata.obs.copy(),
        var=new_var,
        uns=adata.uns.copy(),
        obsm={k: v.copy() for k, v in adata.obsm.items()},
        obsp={k: v.copy() for k, v in adata.obsp.items()},
    )

    for layer_name, layer in adata.layers.items():
        new_adata.layers[layer_name] = _reindex_columns(layer)

    for varm_name, varm in adata.varm.items():
        new_adata.varm[varm_name] = _reindex_rows(varm)

    if adata.raw is not None:
        log(
            WARNING,
            "[harmonize] reindex — adata.raw holds the pre-harmonization gene space "
            "and is dropped; keep a copy of the input file if you need it",
        )

    n_added = int((~present).sum())
    n_dropped = n_source - int(present.sum())
    log(
        INFO,
        "[harmonize] reindex — %d target genes | added %d zero-cols | dropped %d genes",
        n_target, n_added, n_dropped,
    )

    return new_adata


# ---------------------------------------------------------------------------
# Federated train / aggregate / evaluate
# ---------------------------------------------------------------------------


def preprocessing_harmonize_client_train(
    config: dict[str, Any],
    partition_id: int | str,
) -> list[np.ndarray]:
    """Read the local AnnData and return gene list + categorical metadata.

    Returns two uint8 arrays packed into the ArrayRecord:
      - ``array[0]``: JSON-encoded sorted list of local gene names.
      - ``array[1]``: JSON-encoded dict with ``cell_types`` and ``batch_labels``.
    """
    client_data_folder = Path(config["client_folder_path"])
    input_file = config.get("input_adata_file", "train.h5ad")

    adata = anndata.read_h5ad(client_data_folder / input_file)
    local_genes: list[str] = sorted(adata.var_names.tolist())

    local_meta = collect_local_categorical_metadata(adata, config, partition_id)

    # The validation file follows the same chain and the model is evaluated on it
    # every round, so its categories belong in the federation's registry as much
    # as the training file's. Collected from train alone, a validation set drawn
    # from a technology no client trains on — a held-out site used for model
    # selection — would be a batch the model has no slot for, and setup would
    # fail on the first evaluate. The slot it gets is never trained, which is the
    # same zero-shot treatment the held-out test technologies receive.
    vio = valid_io(config)
    if vio is not None:
        valid_meta = collect_local_categorical_metadata(vio.read_input(), config, partition_id)
        for key in ("cell_types", "batch_labels"):
            local_meta[key] = sorted(set(local_meta[key]) | set(valid_meta[key]))
        for n_key, src in (("n_cell_types", "cell_types"), ("n_batches", "batch_labels")):
            if n_key in local_meta:
                local_meta[n_key] = len(local_meta[src])

    log(
        INFO,
        "[client] harmonize train — %d genes | cell_types=%d | batch_labels=%r",
        len(local_genes), len(local_meta["cell_types"]), local_meta["batch_labels"],
    )

    return [
        to_array(local_genes),  # array[0]: gene list
        to_array(local_meta),   # array[1]: categorical metadata
    ]


def preprocessing_harmonize_server_aggregate(
    config: dict[str, Any],
    client_gene_arrays: list[np.ndarray],
    client_meta_arrays: list[np.ndarray],
    num_clients: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the harmonized gene list and global metadata from per-client payloads.

    Returns two uint8 arrays to be broadcast back to clients:
      - ``result[0]``: JSON-encoded harmonized gene list.
      - ``result[1]``: JSON-encoded global ``metadata.json`` dict.

    The custom strategy (``HarmonizationStrategy``) bypasses FedAvg and passes
    raw per-client arrays directly — FedAvg's arithmetic mean is meaningless
    for byte-encoded payloads.
    """
    server_folder = Path(config["server_folder_path"])
    strategy_name: str = config.get("harmonization_strategy", "intersection")
    min_fraction: float = config_float(config, "min_clients_fraction", 0.8)

    # --- harmonize gene sets ---
    gene_sets = [set(from_array(arr)) for arr in client_gene_arrays]

    log(
        INFO,
        "[server] harmonize aggregate — strategy=%r, clients=%d, gene-set sizes: %s",
        strategy_name, num_clients, [len(gs) for gs in gene_sets],
    )

    if strategy_name not in _STRATEGIES:
        raise ValueError(
            f"Unknown harmonization_strategy: {strategy_name!r}. "
            f"Choose one of: {sorted(_STRATEGIES)}"
        )

    if strategy_name == "union_threshold":
        harmonized = _STRATEGIES[strategy_name](gene_sets, min_clients_fraction=min_fraction)
    else:
        harmonized = _STRATEGIES[strategy_name](gene_sets)

    log(INFO, "[server] harmonize aggregate — harmonized gene set: %d genes", len(harmonized))

    # --- aggregate categorical metadata ---
    per_client_meta = [from_array(arr) for arr in client_meta_arrays]
    metadata = aggregate_categorical_metadata(per_client_meta, harmonized, config, num_clients)

    # --- persist on server ---
    # This app creates metadata.json; later steps update it key by key.
    metadata_path = server_folder / config.get("metadata_file", "metadata.json")
    save_json(metadata_path, metadata)
    log(
        INFO,
        "[server] harmonize aggregate — saved metadata to %s "
        "(cell_types=%d, batches=%d)",
        metadata_path, metadata["n_cell_types"], metadata["n_batches"],
    )

    return to_array(harmonized), to_array(metadata)


def preprocessing_harmonize_client_evaluate(
    config: dict[str, Any],
    received_genes: np.ndarray,
    received_metadata: np.ndarray,
) -> tuple[list[str], dict[str, Any]]:
    """Reindex the local AnnData to the harmonized gene set and write outputs.

    Writes:
      - the harmonized AnnData to ``output_adata_file``
      - the harmonized validation file to ``valid_output_file``, when there is
        one — it has to live in the same gene space as the training file
      - ``metadata.json`` (the global metadata, identical on every client and
        on the server, consumed by the preprocessing and training apps)
    """
    client_data_folder = Path(config["client_folder_path"])
    input_file = config.get("input_adata_file", "train.h5ad")
    output_file = config.get("output_adata_file", "train_harmonized.h5ad")

    harmonized_genes = from_array(received_genes)
    metadata: dict[str, Any] = from_array(received_metadata)

    log(
        INFO,
        "[client] harmonize evaluate — received %d genes, "
        "cell_types=%d, batches=%d",
        len(harmonized_genes), metadata["n_cell_types"], metadata["n_batches"],
    )

    adata = anndata.read_h5ad(client_data_folder / input_file)

    n_before = adata.n_vars
    adata_harmonized = reindex_adata(adata, harmonized_genes)

    output_path = client_data_folder / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata_harmonized.write_h5ad(output_path)

    save_json(
        client_data_folder / config.get("metadata_file", "metadata.json"),
        metadata,
    )

    vio = valid_io(config)
    if vio is not None:
        vio.write_output(reindex_adata(vio.read_input(), harmonized_genes))

    log(
        INFO,
        "[client] harmonize evaluate — %d → %d genes, saved to %s%s",
        n_before, adata_harmonized.n_vars, output_file,
        "" if vio is None else f" (+ {vio.output_file})",
    )

    return harmonized_genes, metadata
