"""BMMC CITE-seq: TOTALVI on RNA + protein, 3 clients (one per site), s4 held out.

Feature selection happens in step1, so the training app reads train.h5ad /
valid.h5ad directly; what it does need is metadata.json, which step3 used to
write and the prepare hook below writes now.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[1]

N_CLIENTS = 3   # s1, s2, s3 — s4 is the held-out test site (see prepare_data.py)


def _scenarios(scenario: str | None) -> dict[str, str]:
    data_root = _PROJECT_ROOT / "data" / "bmmc" / "data_federated"
    names = [scenario] if scenario else ["main", "iid"]
    return {name: str(data_root / name) for name in names}


def _write_metadata(scenario_name: str, data_dir: str) -> None:
    """Write the metadata.json the training app reads, on the server and every client.

    The genes and the protein count come from the data step1 produced; the batch
    labels are the union over the clients, so that every one of them encodes the
    same categories in the same order.
    """
    data_path = Path(data_dir)
    server_meta = data_path / "data_server" / "metadata.json"
    client_metas = [data_path / f"data_client_{cid}" / "metadata.json" for cid in range(N_CLIENTS)]
    if server_meta.exists() and all(p.exists() for p in client_metas):
        print(f"[{scenario_name}] metadata.json already exists, skipping")
        return

    adata0 = anndata.read_h5ad(data_path / "data_client_0" / "train.h5ad")
    genes = adata0.var_names.tolist()
    n_proteins = int(adata0.obsm["protein_counts"].shape[1])

    batch_labels: set[str] = set()
    for cid in range(N_CLIENTS):
        ad = anndata.read_h5ad(data_path / f"data_client_{cid}" / "train.h5ad")
        batch_labels.update(ad.obs["batch"].astype(str).unique().tolist())

    payload = json.dumps({
        "genes":        genes,
        "n_genes":      len(genes),
        "batch_labels": sorted(batch_labels),
        "n_batches":    len(batch_labels),
        "n_proteins":   n_proteins,
    }, indent=2)

    server_meta.parent.mkdir(parents=True, exist_ok=True)
    server_meta.write_text(payload)
    for p in client_metas:
        p.write_text(payload)

    print(f"[{scenario_name}] metadata.json written "
          f"(genes={len(genes)}, batches={sorted(batch_labels)}, proteins={n_proteins})")


DATASET = {
    "name": "bmmc",
    "federation": "local-simulation-3",        # 3 sites = 3 clients
    "scenarios": _scenarios,
    "prepare": _write_metadata,
    "run_config": {"train_file": "train.h5ad", "valid_file": "valid.h5ad"},
    "best_params": _HERE / "best_hyperparams.json",
}

MODELS = {
    "totalvi": {
        "model_type": "totalvi",
        "label": "TOTALVI",
        "arch": {"n_latent": 20, "n_layers": 2, "n_hidden": 256, "seed": 42},
        "common": {
            "early_stopping_patience":   20,
            "early_stopping_min_delta":  1.0,
            "early_stopping_min_rounds": 30,
        },
        "tuning_rounds": 100,
        "final_rounds": 200,
        "final_rounds_fedadam": 300,
        "es_patience": 15,
        "pruner_warmup": {"fedavg": 5, "fedprox": 10, "fedadam": 10},
    },
}
