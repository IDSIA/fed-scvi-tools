"""Model-agnostic glue between the Flower apps and the architectures.

Which model is trained is decided by the ``model_type`` run-config key and
resolved through ``app.registry``; nothing here knows about a specific model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anndata
from flwr.app import ArrayRecord, Context

from app.registry import get_architecture
from app.task_utils import config_int

_METADATA_FILENAME = "metadata.json"


def load_metadata(folder: Path, filename: str = _METADATA_FILENAME) -> dict[str, Any]:
    """Load metadata.json from *folder*.  Returns an empty dict if absent."""
    path = folder / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _client_folder(context: Context, client_id) -> Path:
    return Path(context.run_config["client_folder_path"].format(partition_id=client_id))


def load_client_state(context: Context, model_type: str):
    """Load this client's data and build its local model.

    Each Flower client holds one data partition (an institution, a sequencing
    technology, ...).  The model is rebuilt from scratch every round; Flower
    overwrites its weights with the global ones right after.

    Returns ``(client_id, adata_train, adata_valid, model)``.
    """
    arch = get_architecture(model_type)
    config = context.run_config

    client_id = context.node_config["partition-id"]
    client_data_folder = _client_folder(context, client_id)

    meta = load_metadata(client_data_folder, config.get("metadata_file", _METADATA_FILENAME))
    arch.check_metadata(meta, str(client_data_folder / _METADATA_FILENAME))

    adata_train = anndata.read_h5ad(
        client_data_folder / config.get("train_file", "train_preprocessed.h5ad"))
    adata_valid = anndata.read_h5ad(
        client_data_folder / config.get("valid_file", "valid_preprocessed.h5ad"))

    seed = config_int(config, "seed", 42)
    model = arch.create(adata_train, meta, config, seed)
    # Register the validation data with the same setup, so evaluation does not
    # log a data transfer on every call.
    arch.register_valid(model, adata_valid, meta, config)

    return client_id, adata_train, adata_valid, model


def create_initial_model(context: Context, model_type: str):
    """Build the server's copy of the model — a container for the global weights.

    The server holds no data, so the model is built on a dummy AnnData carrying
    the federation's genes and categories from metadata.json.
    """
    arch = get_architecture(model_type)
    config = context.run_config

    server_folder = Path(config["server_folder_path"])
    meta = load_metadata(server_folder, config.get("metadata_file", _METADATA_FILENAME))
    arch.check_metadata(meta, str(server_folder / _METADATA_FILENAME))

    seed = config_int(config, "seed", 42)
    adata_dummy = arch.dummy_adata(meta, config)
    print(f"[INFO] Server model: {model_type} on {len(meta['genes'])} genes, "
          f"{len(meta['batch_labels'])} batches (seed={seed})")
    return arch.create(adata_dummy, meta, config, seed)


# ============================================================
# Model saving helpers
# ============================================================


def save_final_model(model, path: str = "./model.pt") -> None:
    """Save the model, with its AnnData, under *path*."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    model.save(path, overwrite=True, save_anndata=True)
    print(f"[INFO] Saved final model to {path}")


def make_arrays_saver(model, set_weights):
    """Return ``callback(arrays, path)`` that loads Flower arrays into *model* and saves it.

    Strategies hand out the global model as a Flower ArrayRecord; *model* is the
    server-side container those weights are poured into before writing to disk.
    """

    def _save(arrays: ArrayRecord, path: str) -> None:
        set_weights(model, arrays.to_numpy_ndarrays())
        # scvi-tools refuses to load a model that was never marked as trained
        model.is_trained = True
        save_final_model(model, path)

    return _save


def make_on_final_arrays(model, set_weights, save_path: str = "./model.pt"):
    """Return ``callback(final_arrays)`` saving the final global model to *save_path*."""
    save_arrays = make_arrays_saver(model, set_weights)

    def _on_final_arrays(final_arrays: ArrayRecord) -> None:
        save_arrays(final_arrays, save_path)

    return _on_final_arrays
