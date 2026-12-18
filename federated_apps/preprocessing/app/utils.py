"""Helpers shared by the federated pipeline apps.

This file is duplicated verbatim in ``federated_apps/harmonization/app/utils.py`` and
``federated_apps/preprocessing/app/utils.py``: Flower packages each app directory on
its own, so the apps cannot import a common module.  ``tests/test_apps.py``
fails if the two copies drift apart — edit one, then copy it over the other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from logging import INFO
from pathlib import Path
from typing import Any

import anndata
import numpy as np
from anndata import AnnData
from flwr.common.logger import log

# ---------------------------------------------------------------------------
# Low-level JSON helpers
# ---------------------------------------------------------------------------


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def _jsonify(obj: Any) -> Any:
    """Recursively convert numpy arrays / scalars to JSON-safe Python types."""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


# ---------------------------------------------------------------------------
# metadata.json helpers
#
# metadata.json is the single source of truth for the entire pipeline.
# Every task reads it, updates one or more keys, and writes it back.
# numpy arrays are stored as plain lists so the file stays human-readable.
# ---------------------------------------------------------------------------

_METADATA_FILENAME = "metadata.json"


def load_metadata(folder: Path, filename: str = _METADATA_FILENAME) -> dict[str, Any]:
    """Load metadata.json from *folder*.  Returns an empty dict if absent."""
    path = folder / filename
    if not path.exists():
        return {}
    return load_json(path)


def save_metadata(
    folder: Path,
    updates: dict[str, Any],
    filename: str = _METADATA_FILENAME,
) -> dict[str, Any]:
    """Merge *updates* into metadata.json and write it back.

    numpy arrays inside *updates* are automatically converted to plain lists
    so the file stays valid JSON.  Returns the full updated dict.
    """
    meta = load_metadata(folder, filename)
    meta.update(_jsonify(updates))
    save_json(folder / filename, meta)
    return meta


# ---------------------------------------------------------------------------
# Run-config helpers
# ---------------------------------------------------------------------------

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_EMPTY_VALUES = (None, "", "None", "none", "null")


def config_bool(config: dict[str, Any], key: str, default: bool = False) -> bool:
    """Read a boolean run-config value.

    ``flwr run --run-config "k='false'"`` delivers the *string* ``"false"``,
    which is truthy in Python — hence the explicit parsing.
    """
    value = config.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_STRINGS
    return bool(value)


def config_float(config: dict[str, Any], key: str, default: float | None = None) -> float | None:
    """Read a numeric run-config value as a float (``None`` when unset).

    Values passed on the command line arrive as strings, so every number read
    from the run config has to be converted before it reaches numpy or scanpy.
    """
    value = config.get(key, default)
    if value in _EMPTY_VALUES:
        return None
    return float(value)


def config_int(config: dict[str, Any], key: str, default: int | None = None) -> int | None:
    """Read a numeric run-config value as an int (``None`` when unset)."""
    value = config_float(config, key, default)
    return None if value is None else int(value)


def resolve_client_config(context: Any) -> tuple[dict[str, Any], int | str]:
    """Copy the run config with ``client_folder_path`` resolved for this client.

    Returns ``(config, partition_id)``.
    """
    partition_id = context.node_config["partition-id"]
    client_data_folder = Path(
        context.run_config["client_folder_path"].format(partition_id=partition_id)
    )
    config = context.run_config.copy()
    config["client_folder_path"] = str(client_data_folder)
    return config, partition_id


# ---------------------------------------------------------------------------
# Gene helpers
# ---------------------------------------------------------------------------


def mask_to_gene_list(all_genes: list[str], mask: np.ndarray) -> list[str]:
    return [gene for gene, keep in zip(all_genes, mask) if keep]


def gene_indices(adata: AnnData, all_genes: list[str], source: str = "adata") -> list[int]:
    """Positions of *all_genes* in ``adata.var_names``, in federation order.

    Raises if the local object is missing any of the federation genes — every
    task addresses genes by this order, so a silent mismatch would apply
    server-side results to the wrong columns.
    """
    missing = set(all_genes) - set(adata.var_names)
    if missing:
        raise ValueError(
            f"{source} is missing {len(missing)} federation genes: "
            f"{sorted(missing)[:10]}{'...' if len(missing) > 10 else ''}"
        )
    return [adata.var_names.get_loc(g) for g in all_genes]


# ---------------------------------------------------------------------------
# Federated aggregation helpers
# ---------------------------------------------------------------------------


def recover_sums(arrays: list[np.ndarray], num_clients: int) -> list[np.ndarray]:
    """Undo FedAvg's averaging to get global sums.

    Every client reports ``client-weight = 1``, so the strategy's weighted mean
    is the arithmetic mean of the per-client statistics and multiplying by the
    number of clients recovers the exact federation-wide sum.
    """
    return [np.asarray(a, dtype=np.float64) * num_clients for a in arrays]


# ---------------------------------------------------------------------------
# Task I/O
#
# Every task reads one AnnData file, writes one AnnData file and updates
# metadata.json in the same folder; TaskIO keeps that boilerplate in one place.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskIO:
    folder: Path
    metadata_file: str
    input_file: str
    output_file: str

    def read_input(self) -> AnnData:
        return anndata.read_h5ad(self.folder / self.input_file)

    def write_output(self, adata: AnnData) -> Path:
        path = self.folder / self.output_file
        path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(path)
        return path

    def load_meta(self) -> dict[str, Any]:
        return load_metadata(self.folder, self.metadata_file)

    def save_meta(self, updates: dict[str, Any]) -> dict[str, Any]:
        return save_metadata(self.folder, updates, self.metadata_file)

    def genes(self) -> list[str]:
        meta = self.load_meta()
        if "genes" not in meta:
            raise ValueError(
                f"'genes' missing from {self.folder / self.metadata_file} — "
                "run the harmonization app before the preprocessing steps"
            )
        return meta["genes"]

    def save_genes(self, genes: list[str]) -> None:
        self.save_meta({"genes": genes, "n_genes": len(genes)})


def client_io(
    config: dict[str, Any],
    *,
    default_input: str = "train.h5ad",
    default_output: str = "train_preprocessed.h5ad",
) -> TaskIO:
    """TaskIO rooted at the client folder."""
    return TaskIO(
        folder=Path(config["client_folder_path"]),
        metadata_file=config.get("metadata_file", _METADATA_FILENAME),
        input_file=config.get("input_adata_file", default_input),
        output_file=config.get("output_adata_file", default_output),
    )


def server_io(config: dict[str, Any]) -> TaskIO:
    """TaskIO rooted at the server folder (metadata only — the server holds no AnnData)."""
    return TaskIO(
        folder=Path(config["server_folder_path"]),
        metadata_file=config.get("metadata_file", _METADATA_FILENAME),
        input_file="",
        output_file="",
    )


# ---------------------------------------------------------------------------
# Validation set
#
# The validation file travels through the pipeline in parallel with the
# training file: every step reads ``valid_adata_file`` and writes
# ``valid_output_file``, exactly as it does for the training file, so the two
# stay comparable and the chain can end after any step.  Steps that must not
# touch the evaluation cells (cell filtering) copy the file through unchanged.
# The chain is optional: with no validation file the steps simply skip it.
# ---------------------------------------------------------------------------


def valid_io(config: dict[str, Any]) -> TaskIO | None:
    """TaskIO for the optional validation file, or ``None`` when there is none."""
    folder = Path(config["client_folder_path"])
    input_file = str(config.get("valid_adata_file", "valid.h5ad") or "")
    if not input_file:
        return None
    if not (folder / input_file).exists():
        log(INFO, "[client] no validation file at %s — skipping it", folder / input_file)
        return None
    return TaskIO(
        folder=folder,
        metadata_file=config.get("metadata_file", _METADATA_FILENAME),
        input_file=input_file,
        output_file=str(config.get("valid_output_file", "valid_preprocessed.h5ad")),
    )


def subset_genes(
    adata: AnnData,
    all_genes: list[str],
    mask: np.ndarray,
    source: str = "adata",
) -> AnnData:
    """Reorder *adata* to the federation gene order and keep the genes in *mask*."""
    indices = gene_indices(adata, all_genes, source=source)
    keep = np.asarray(mask).ravel().astype(bool)
    return adata[:, indices][:, keep].copy()
