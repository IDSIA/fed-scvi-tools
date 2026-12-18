"""scVI on each client alone — the "Each client alone" columns of the summary figure.

For every partition and every client: one scVI model trained on that client's own
cells only, with the same architecture and the same stopping rule as the
centralised baseline. It reads the federated preprocessing output
(train_preprocessed / valid_preprocessed), so it sees exactly the genes the
federated model sees, and it carries the federation's batch categories so the
held-out cells of every batch can be mapped onto it at evaluation time (only its
own batch slot is ever trained).

Run after the federated step, which is what writes the preprocessed files.
Epochs: UVA_MAX_EPOCHS (default 400), as for the centralised baseline.

Usage: python scripts/uva/train_single_clients.py
Output: experiments/uva/<partition>/scvi_single_<client>/
"""
import json
import os
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from paths import EXP, FED as DATA
from utils_train import ARCH_FIXED, BATCH_KEY, LAYER, save_model, train_scvi
SPLITS = ["by_tissue", "by_platform"]

MAX_EPOCHS = int(os.environ.get("UVA_MAX_EPOCHS", 400))
CFG = {"max_epochs": MAX_EPOCHS, "patience": 45, "min_epochs": min(50, MAX_EPOCHS), "seed": 42}
ARCH = {**ARCH_FIXED, "dropout_rate": 0.2, "n_layers": 2}     # = the centralised baseline


def main() -> None:
    for split in SPLITS:
        split_dir = DATA / split
        meta_path = split_dir / "data_server" / "metadata.json"
        if not meta_path.exists():
            print(f"[SKIP] {split}: not preprocessed yet (run the federated step first)")
            continue
        batch_labels = json.loads(meta_path.read_text())["batch_labels"]

        for client in sorted(split_dir.glob("data_client_*"), key=lambda p: int(p.name.split("_")[-1])):
            train = anndata.read_h5ad(client / "train_preprocessed.h5ad")
            valid = anndata.read_h5ad(client / "valid_preprocessed.h5ad")
            name = str(train.obs[BATCH_KEY].iloc[0])
            out = EXP / split / f"scvi_single_{name}"
            hist = out / "logs" / "single_scvi_history.json"
            if hist.exists():
                print(f"[SKIP] {split}/{name} — done")
                continue
            for d in (out / "logs", out / "models"):
                d.mkdir(parents=True, exist_ok=True)

            adata = anndata.concat([train, valid], axis=0)
            # the federation's batch order: same one-hot as every other model of
            # this partition, so the held-out cells of any batch map onto it
            adata.obs[BATCH_KEY] = pd.Categorical(adata.obs[BATCH_KEY].astype(str),
                                                  categories=batch_labels)
            adata.layers[LAYER] = np.round(
                adata.layers[LAYER].toarray() if hasattr(adata.layers[LAYER], "toarray")
                else adata.layers[LAYER]).astype(np.float32)
            print(f"\n[{split}] {name} alone: {train.n_obs} train / {valid.n_obs} valid cells")
            model = train_scvi(adata, arch=ARCH, train_frac=train.n_obs / adata.n_obs,
                               max_epochs=CFG["max_epochs"], patience=CFG["patience"],
                               min_epochs=CFG["min_epochs"], seed=CFG["seed"])
            save_model(model, model_path=str(out / "models" / "single_scvi"), history_path=str(hist))
            print(f"  [DONE] {out}")


if __name__ == "__main__":
    main()
