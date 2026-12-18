"""Pancreas: the reference dataset, scVI and scANVI, 7 clients (one per technology)."""

from __future__ import annotations

import time
from pathlib import Path

from utils_preprocess import FINAL_FILE, run_pipeline

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[1]

_SPLITS = ["split1", "split2", "split3", "split4", "split5", "iid"]


def _scenarios(scenario: str | None) -> dict[str, str]:
    """All CV splits by default; the pre-tuned run uses the single 'demo' split."""
    data_root = _PROJECT_ROOT / "data" / "pancreas" / "data_federated"
    names = [scenario] if scenario else _SPLITS
    return {name: str(data_root / name) for name in names}


def _prepare(scenario_name: str, base_dir: str) -> None:
    """Run the federated preprocessing apps on this split, once.

    A .preprocessing_lock / .preprocessing_done marker pair keeps parallel scVI
    and scANVI processes from both triggering it.
    """
    base      = Path(base_dir)
    done_flag = base / ".preprocessing_done"
    lock_flag = base / ".preprocessing_lock"
    final     = base / "data_client_0" / FINAL_FILE

    if done_flag.exists() or final.exists():
        return

    if lock_flag.exists():
        print(f"[{scenario_name}] preprocessing in progress (another process), waiting...")
        deadline = time.time() + 3600
        while lock_flag.exists() and not done_flag.exists():
            if time.time() > deadline:
                raise RuntimeError(f"[{scenario_name}] Timed out waiting for preprocessing lock")
            time.sleep(5)
        if not (done_flag.exists() or final.exists()):
            raise RuntimeError(
                f"[{scenario_name}] Lock released but output missing — other process may have crashed")
        return

    lock_flag.touch()
    try:
        run_pipeline(scenario_name, base_dir,
                     federation=DATASET["federation"], n_clients=DATASET["n_clients"])
        done_flag.touch()
    finally:
        lock_flag.unlink(missing_ok=True)


DATASET = {
    "name": "pancreas",
    "federation": "local-simulation",          # the federation decides the client count
    "n_clients": 7,                            # one per sequencing technology
    "scenarios": _scenarios,
    "prepare": _prepare,
}

# Shared by both architectures here; scANVI converges more slowly, hence its
# longer trials and more patient pruner.
_COMMON = {
    "early_stopping_patience":   20,
    "early_stopping_min_rounds": 50,
    # The client rebuilds model and trainer every round, so scvi-tools' own KL
    # warmup restarts from zero each time and the weight never gets near 1 —
    # about 0.01 here. Warming it up across rounds instead is what the BMMC
    # comparison measures: 1404 vs 1656 validation ELBO and 0.845 vs 0.816 kNN
    # accuracy, legacy being the worse one. Same value as the other datasets.
    "kl_warmup_rounds":          40,
    # A fixed seed per round also fixes the local train/val split and the
    # minibatch order, so every round sees exactly the same data in the same
    # order; this varies them while staying reproducible.
    "seed_per_round":            True,
    # DataLoader workers forked from the multi-threaded Ray actor can inherit a
    # held lock and never return — the hang that froze scANVI split1 at round
    # 217. 0 loads in the actor's own thread; checked to give identical numbers.
    "dataloader_workers":        0,
}
_ARCH = {"dropout_rate": 0.2, "n_layers": 2, "seed": 42}

MODELS = {
    "scvi": {
        "model_type": "scvi",
        "label": "scVI",
        "arch": _ARCH,
        "common": _COMMON,
        "tuning_rounds": 100,
        "final_rounds": 400,
        "final_rounds_fedadam": 600,
        "es_patience": 15,
        "pruner_warmup": {"fedavg": 5, "fedprox": 10, "fedadam": 10},
        # --mode pretuned: median across the 5 CV folds of the full Optuna search
        # (experiments/pancreas/split{1..5}/scvi_*_tuning/logs/best_params.json)
        "pretuned": {
            "fedavg":  {"num_local_epochs": 4},
            "fedprox": {"num_local_epochs": 5, "mu": 0.05},
            "fedadam": {"num_local_epochs": 3, "eta": 0.003, "tau": 0.01},
        },
    },
    "scanvi": {
        "model_type": "scanvi",
        "label": "scANVI",
        "arch": _ARCH,
        "common": _COMMON,
        "tuning_rounds": 150,
        "final_rounds": 400,
        "final_rounds_fedadam": 600,
        "es_patience": 20,
        "pruner_warmup": {"fedavg": 10, "fedprox": 10, "fedadam": 10},
        # as above, from experiments/pancreas/split{1..5}/scanvi_*_tuning/
        "pretuned": {
            "fedavg":  {"num_local_epochs": 5},
            "fedprox": {"num_local_epochs": 3, "mu": 0.05},
            "fedadam": {"num_local_epochs": 2, "eta": 0.003, "tau": 0.01},
        },
    },
}
