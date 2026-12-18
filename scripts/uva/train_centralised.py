"""
Train centralised scVI and scANVI baselines for every data split.
Preprocesses raw client data centrally and saves to data/{dataset}/data_centralized/{split}/.
Outputs land in experiments/{dataset}/{split}/scvi_centralized/ and scanvi_centralized/.
"""
import argparse
import os
from pathlib import Path

import scvi

from utils_train import (
    ARCH_FIXED,
    preprocess_centralised,
    load_centralised,
    save_model,
    train_scanvi_scratch,
    train_scvi,
)

from paths import CENTR, EXP

_PROJECT_ROOT    = Path(__file__).resolve().parents[2]
EXP_ROOT         = EXP
DATA_CENTRAL_DIR = CENTR

import sys as _sys
_sys.path.insert(0, str(_PROJECT_ROOT / "federated_apps" / "training"))
import json
import anndata
import numpy as np
from app.task_utils import get_loss  # noqa: E402

SPLITS = ["by_tissue", "by_platform"]   # the two partitions, not CV folds
# UVA_MODELS="scvi scanvi" adds the scANVI baseline; the summary figure needs scVI only
MODELS = set(os.environ.get("UVA_MODELS", "scvi").split())

# UVA_MAX_EPOCHS shortens the baseline for a check that everything runs and that
# the figures come out; leave it unset for a real run.
_CFG = {
    "DROPOUT_RATE": 0.2,
    "N_LAYERS":     2,
    "MAX_EPOCHS":   int(os.environ.get("UVA_MAX_EPOCHS", 400)),
    "PATIENCE":     45,
    "MIN_EPOCHS":   min(50, int(os.environ.get("UVA_MAX_EPOCHS", 400))),
    "SEED":         42,
}

_ARCH = {**ARCH_FIXED, "dropout_rate": _CFG["DROPOUT_RATE"], "n_layers": _CFG["N_LAYERS"]}


def _done(path: Path) -> bool:
    return path.exists()


for split_name in SPLITS:
    exp_root  = EXP_ROOT / split_name
    centr_dir = DATA_CENTRAL_DIR / split_name

    scvi_hist   = exp_root / "scvi_centralized"   / "logs" / "centr_scvi_history.json"
    scanvi_hist = exp_root / "scanvi_centralized"  / "logs" / "centr_scanvi_history.json"

    if _done(scvi_hist) and ("scanvi" not in MODELS or _done(scanvi_hist)):
        print(f"\n[SKIP] {split_name} — all done")
        continue

    print(f"\n{'='*60}\n  {split_name}\n{'='*60}")

    if not (centr_dir / "train.h5ad").exists():
        preprocess_centralised(str(centr_dir))

    adata_all, adata_scanvi, train_frac, _ = load_centralised(str(centr_dir))

    # ── scVI ──────────────────────────────────────────────────────────────────
    if not _done(scvi_hist):
        scvi_dir = exp_root / "scvi_centralized"
        for d in [scvi_dir / "logs", scvi_dir / "models"]:
            d.mkdir(parents=True, exist_ok=True)
        model = train_scvi(
            adata_all, arch=_ARCH, train_frac=train_frac,
            max_epochs=_CFG["MAX_EPOCHS"], patience=_CFG["PATIENCE"],
            min_epochs=_CFG["MIN_EPOCHS"], seed=_CFG["SEED"],
        )
        save_model(
            model,
            model_path=str(scvi_dir / "models" / "centr_scvi"),
            history_path=str(scvi_hist),
        )
        # scvi's logged elbo_validation is not the per-cell -ELBO the federated
        # server reports (measured: 1519.8 against 790.7 on the same cells, same
        # model). The level that *is* comparable, with the same function:
        _valid = anndata.read_h5ad(centr_dir / "valid.h5ad")
        _valid.obs["_indices"] = np.arange(_valid.n_obs)
        _m = scvi.model.SCVI.load(str(scvi_dir / "models" / "centr_scvi"), adata=_valid)
        (scvi_dir / "logs" / "centr_scvi_valid_elbo.json").write_text(json.dumps(
            {"valid_elbo": get_loss(_m, _valid), "n_valid": int(_valid.n_obs),
             "note": "-get_elbo per cell in eval mode, the federated server's convention"}))
        print(f"  [DONE] scVI → {scvi_dir}")

    # ── scANVI ────────────────────────────────────────────────────────────────
    if "scanvi" not in MODELS:
        pass                    # the summary figure is scVI only
    elif adata_scanvi is None:
        print(f"  [SKIP] scANVI — no cell-type labels in this dataset")
    elif not _done(scanvi_hist):
        scanvi_dir = exp_root / "scanvi_centralized"
        for d in [scanvi_dir / "logs", scanvi_dir / "models"]:
            d.mkdir(parents=True, exist_ok=True)
        model = train_scanvi_scratch(
            adata_scanvi, arch=_ARCH, train_frac=train_frac,
            max_epochs=_CFG["MAX_EPOCHS"], patience=_CFG["PATIENCE"],
            min_epochs=_CFG["MIN_EPOCHS"], seed=_CFG["SEED"],
        )
        save_model(
            model,
            model_path=str(scanvi_dir / "models" / "centr_scanvi"),
            history_path=str(scanvi_hist),
        )
        print(f"  [DONE] scANVI → {scanvi_dir}")

print("\nAll centralised baselines done.")
