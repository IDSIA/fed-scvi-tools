"""Every scVI model of the run, scored on the held-out cells with every metric.

Per partition: the centralised model, the federated one (FedAvg) and one model per
client alone, each mapped onto the test cells the scArches way and scored with the
scIB-style set in scripts/lib/metrics.py:

  biological conservation  NMI, ARI, ASW cell type, kNN accuracy,
                           isolated-label F1, isolated-label ASW
  batch correction         ASW batch, EBM (batch entropy), graph connectivity

The test set depends on UVA_TEST (paths.py):

  random   15% of the cells, shared by both partitions; every test cell comes from
           a site the models know, so the mapping retrains nothing.
  holdout  one whole site per partition, never seen in training. The models have
           no weights for that batch yet, so the standard scArches step trains
           them on the test cells (only the new batch's weights, no labels).
           With a single batch in the test set the batch metrics and the
           isolated-label ones are undefined: they come out as n/a.

The batch of a test cell is the partition's own column (tissue in one, platform in
the other), read from dataset_info.json. Without a cell-type column (no level_1)
only the batch metrics that need no labels are computed; the rest are NaN.
The isolated-label metrics are NaN too when no cell type is confined to a single
batch — the library returns 0.0 then, which would read as a score.

Usage: python scripts/uva/evaluate_all.py
Output: experiments/<uva|uva_holdout>/metrics.json (read by plot_summary.py)
"""
import json
import os
import sys
import warnings
from pathlib import Path

import anndata
import numpy as np
import scanpy as sc
import scvi
import torch

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))
from lib.metrics import (asw_batch, asw_cell_type, ari_score, compute_all_metrics,  # noqa: E402
                         ebm_score, graph_connectivity, knn_accuracy, nmi_score)
from paths import EXP, FED as DATA  # noqa: E402

SPLITS = ["by_tissue", "by_platform"]
LABELS_KEY, BATCH_KEY, LAYER = "level_1", "batch", "counts"
METRICS = ["NMI", "ARI", "ASW_CT", "KNN_Acc", "ILF1", "ILS", "ASW_B", "EBM", "GC"]
#: holdout mode: epochs of the scArches step on the unseen site (the scvi-tools
#: tutorial's 200); run_all.sh shortens it together with the training budget
QUERY_EPOCHS = int(os.environ.get("UVA_QUERY_EPOCHS", 200))


def load_test(path: Path) -> anndata.AnnData:
    test = anndata.read_h5ad(path)
    if LAYER not in test.layers:
        test.layers[LAYER] = test.X.copy()
    dense = test.layers[LAYER].toarray() if hasattr(test.layers[LAYER], "toarray") else test.layers[LAYER]
    test.layers[LAYER] = np.round(dense).astype(np.float32)
    return test


def latent_of(model_path: Path, adata_test: anndata.AnnData, query_epochs: int) -> np.ndarray:
    q = adata_test.copy()
    scvi.model.SCVI.prepare_query_anndata(q, str(model_path))
    model = scvi.model.SCVI.load_query_data(q, str(model_path))
    if query_epochs:
        # a batch the model has never seen: fit its new weights, nothing else
        model.train(max_epochs=query_epochs, plan_kwargs={"weight_decay": 0.0},
                    datasplitter_kwargs={"num_workers": 0})
    else:
        model.train(max_epochs=0)
    return model.get_latent_representation()


def bio_only(lat: anndata.AnnData, k: int = 15, resolution: float = 0.5) -> dict:
    """The metrics that need cell types but not several batches."""
    sc.pp.neighbors(lat, use_rep="X", n_neighbors=k)
    sc.tl.leiden(lat, resolution=resolution, random_state=42, flavor="igraph",
                 n_iterations=2, directed=False, key_added="_clusters")
    return {"NMI": nmi_score(lat, LABELS_KEY), "ARI": ari_score(lat, LABELS_KEY),
            "ASW_CT": asw_cell_type(lat, LABELS_KEY), "KNN_Acc": knn_accuracy(lat, LABELS_KEY, k=k),
            "GC": graph_connectivity(lat, LABELS_KEY, k=k)}


def score(latent: np.ndarray, obs, has_labels: bool, has_isolated: bool) -> dict:
    one_batch = obs[BATCH_KEY].nunique() < 2
    if has_labels and one_batch:
        m = bio_only(anndata.AnnData(X=latent, obs=obs[[LABELS_KEY, BATCH_KEY]].copy()))
    elif has_labels:
        lat = anndata.AnnData(X=latent, obs=obs[[LABELS_KEY, BATCH_KEY]].copy())
        m = compute_all_metrics(lat, label_key=LABELS_KEY, batch_key=BATCH_KEY)
        if not has_isolated:
            m["ILF1"] = m["ILS"] = float("nan")
    elif one_batch:
        m = {}                     # nothing is defined: no labels, one batch
    else:
        lat = anndata.AnnData(X=latent, obs=obs[[BATCH_KEY]].copy())
        sc.pp.neighbors(lat, use_rep="X", n_neighbors=15)
        m = {"EBM": ebm_score(lat, BATCH_KEY, k=15), "ASW_B": asw_batch(lat, BATCH_KEY)}
    return {k: float(m.get(k, float("nan"))) for k in METRICS}


def main() -> None:
    info = json.loads((DATA / "dataset_info.json").read_text())
    test_info = info.get("test", {"mode": "random", "held_out": {}})
    holdout = test_info["mode"] == "holdout"
    query_epochs = QUERY_EPOCHS if holdout else 0
    has_labels = bool(info.get("has_labels"))
    print(f"[uva] test set: {test_info['mode']} | cell-type labels: "
          f"{'yes' if has_labels else 'no — batch metrics only'}")
    shared = load_test(DATA / "test.h5ad") if (DATA / "test.h5ad").exists() else None

    out = {"has_labels": has_labels, "metrics": METRICS, "test": test_info, "partitions": {}}
    for split in SPLITS:
        column = info["partitions"][split]
        t = load_test(DATA / split / "test.h5ad") if holdout else shared.copy()
        t.obs[BATCH_KEY] = t.obs[column].astype(str)
        has_split_labels = has_labels and LABELS_KEY in t.obs
        has_isolated = has_split_labels and t.obs[BATCH_KEY].nunique() > 1 and any(
            t.obs.loc[t.obs[LABELS_KEY] == ct, BATCH_KEY].nunique() == 1
            for ct in t.obs[LABELS_KEY].unique())
        held = test_info["held_out"].get(split)
        print(f"\n[{split}] {t.n_obs} test cells"
              + (f", all from {held} (unseen in training)" if held else ""))
        if has_split_labels and not has_isolated and not holdout:
            print(f"  [{split}] no cell type confined to one {column}: isolated-label metrics n/a")

        root = EXP / split
        models = {"Centralised": root / "scvi_centralized" / "models" / "centr_scvi"}
        fed = sorted(root.glob("scvi_fedavg_*/models/fed_scvi"))
        if fed:
            models["FedAvg"] = fed[0]
        clients = {d.name.replace("scvi_single_", ""): d / "models" / "single_scvi"
                   for d in sorted(root.glob("scvi_single_*"))}

        res = {"column": column, "held_out": held, "n_test": int(t.n_obs), "models": {}, "clients": {}}
        for group, items in (("models", models), ("clients", clients)):
            for name, path in items.items():
                if not path.exists():
                    print(f"  [{split}] {name}: SKIP — no model at {path}")
                    continue
                m = score(latent_of(path, t, query_epochs), t.obs, has_split_labels, has_isolated)
                res[group][name] = m
                print(f"  [{split}] {name:<14}" + "  ".join(
                    f"{k}={v:.3f}" for k, v in m.items() if not np.isnan(v)))
        out["partitions"][split] = res

    path = EXP / "metrics.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nmetrics -> {path}")


if __name__ == "__main__":
    main()
