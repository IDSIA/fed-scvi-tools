"""Preprocessing steps that need no communication.

Each client can run these on its own data, but they still go through the
federation so that a pipeline is a single ordered list of steps and every step
reads and writes the same files.  The server only passes a dummy array through.
"""

from __future__ import annotations

from logging import INFO
from typing import Any, Callable

import scanpy as sc
from anndata import AnnData
from flwr.common.logger import log

from app.utils import client_io, config_bool, config_float, config_int, valid_io


def _run_local_step(
    config: dict[str, Any],
    transform: Callable[[AnnData], None],
    *,
    name: str,
    default_output: str,
    apply_to_valid: bool = True,
) -> None:
    """Apply an in-place transform to the training file and, in parallel, to the
    validation file — copied through unchanged when the step must not touch it."""
    io = client_io(config, default_output=default_output)

    adata = io.read_input()
    n_obs_before = adata.n_obs
    transform(adata)
    io.write_output(adata)

    vio = valid_io(config)
    if vio is not None:
        adata_valid = vio.read_input()
        if apply_to_valid:
            transform(adata_valid)
        vio.write_output(adata_valid)

    log(INFO, "[client] %s — %d → %d cells, saved to %s%s",
        name, n_obs_before, adata.n_obs, io.output_file,
        "" if vio is None else f" (+ {vio.output_file})")


def preprocessing_filter_cells_local(config: dict[str, Any]) -> None:
    """Local-only cell filtering.

    Not applied to the validation file: dropping evaluation cells would change
    what the metrics are computed on.
    """

    thresholds = {name: config_int(config, name)
                  for name in ("min_counts", "min_genes", "max_counts", "max_genes")}

    def transform(adata: AnnData) -> None:
        for name, value in thresholds.items():
            if value is not None:
                sc.pp.filter_cells(adata, **{name: value})

    _run_local_step(config, transform, name="filter_cells",
                    default_output="train_filter_cells.h5ad", apply_to_valid=False)


def preprocessing_normalize_total_local(config: dict[str, Any]) -> None:
    """Local-only total-count normalization."""
    target_sum = config_float(config, "target_sum", 1e4)

    def transform(adata: AnnData) -> None:
        # Save raw counts before normalization — required by scVI/scANVI.
        # Only set if not already present (e.g. set by the harmonization step).
        if "counts" not in adata.layers:
            adata.layers["counts"] = adata.X.copy()

        sc.pp.normalize_total(
            adata,
            target_sum=target_sum,
            exclude_highly_expressed=config_bool(config, "exclude_highly_expressed", False),
            max_fraction=config_float(config, "max_fraction", 0.05),
        )

    _run_local_step(config, transform, name=f"normalize_total(target_sum={target_sum})",
                    default_output="train_normalized.h5ad")


def preprocessing_log1p_local(config: dict[str, Any]) -> None:
    """Local-only log1p transformation.

    The base is recorded in metadata.json because scanpy stores it in
    ``uns["log1p"]``, which has to be dropped before writing HDF5 — and the HVG
    step needs it to undo the transformation.
    """
    log1p_base = config_float(config, "log1p_base")

    def transform(adata: AnnData) -> None:
        if log1p_base is None:
            sc.pp.log1p(adata)
        else:
            sc.pp.log1p(adata, base=log1p_base)

        # scanpy writes {"base": None} into uns["log1p"] when base is not set,
        # which older anndata versions cannot deserialize from HDF5
        adata.uns.pop("log1p", None)

    _run_local_step(config, transform, name=f"log1p(base={log1p_base})",
                    default_output="train_log1p.h5ad")

    client_io(config).save_meta({"log1p_base": log1p_base})
