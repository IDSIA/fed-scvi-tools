"""UVA plaque dataset: the same cells partitioned two ways, scVI and scANVI.

  by_tissue    one client per artery             (4 clients)
  by_platform  one client per sequencing platform (3 clients)

The two partitions have different client counts, and the client count is a
property of the Flower federation, not of the run — so they are run one at a
time. scripts/uva/run_all.sh passes the right federation for each; running
scripts/train.py by hand needs --scenario together with --federation.

Every client carries obs["batch"] set to the category that defines it
(prepare_data.py writes it), so one batch key covers both partitions.
"""
from __future__ import annotations

import time
from pathlib import Path

from paths import FED, NAME
from utils_preprocess import FINAL_FILE, run_pipeline

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[1]

#: scenario -> the federation that starts that many supernodes, and the client
#: count the preprocessing steps check their outputs against.
FEDERATIONS = {
    "by_tissue":   ("local-simulation-4", 4),
    "by_platform": ("local-simulation-3", 3),
}


def _scenarios(scenario: str | None) -> dict[str, str]:
    data_root = FED          # depends on UVA_TEST (paths.py)
    names = [scenario] if scenario else list(FEDERATIONS)
    return {name: str(data_root / name) for name in names}


def _prepare(scenario_name: str, base_dir: str) -> None:
    """Run the federated preprocessing apps on this partition, once.

    A .preprocessing_lock / .preprocessing_done marker pair keeps parallel scVI
    and scANVI processes from both triggering it.
    """
    base = Path(base_dir)
    done_flag = base / ".preprocessing_done"
    lock_flag = base / ".preprocessing_lock"
    final = base / "data_client_0" / FINAL_FILE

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

    # The federation has to match this partition's client count, whatever the
    # profile was created with: run_all.sh runs one partition per invocation.
    # run_all.sh counts the clients the data actually produced and passes the
    # matching federation (--federation / --n-clients), so a dataset with a
    # different number of tissues or platforms preprocesses correctly too.
    federation, n_clients = DATASET["federation"], DATASET["n_clients"]
    lock_flag.touch()
    try:
        run_pipeline(scenario_name, base_dir, federation=federation, n_clients=n_clients)
        done_flag.touch()
    finally:
        lock_flag.unlink(missing_ok=True)


DATASET = {
    "name": NAME,            # experiments/uva or experiments/uva_holdout
    # Overridden per partition by run_all.sh; the 4-client one is the default so
    # that a bare `--scenario by_tissue` does the right thing.
    "federation": "local-simulation-4",
    "n_clients": 4,
    "scenarios": _scenarios,
    "prepare": _prepare,
    "run_config": {
        # One client is one batch in both partitions (prepare_data.py writes it),
        # and every biological metric keys on level_1.
        "batch_key": "batch",
        "labels_key": "level_1",
    },
}

_COMMON = {
    "early_stopping_patience":   20,
    "early_stopping_min_rounds": 50,
    # The client rebuilds model and trainer every round, so scvi-tools' own KL
    # warmup would restart from zero each time and never get near 1. Warming it
    # up across rounds instead is what the other datasets here do.
    "kl_warmup_rounds":          40,
    # A fixed seed per round would also fix the local train/val split and the
    # minibatch order; this varies them while staying reproducible.
    "seed_per_round":            True,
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
        # Starting points carried over from the pancreas search: this dataset has
        # not been tuned yet, so --mode pretuned is a quick first pass, not a
        # tuned result. Run --mode tuning to replace them.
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
        "pretuned": {
            "fedavg":  {"num_local_epochs": 5},
            "fedprox": {"num_local_epochs": 3, "mu": 0.05},
            "fedadam": {"num_local_epochs": 2, "eta": 0.003, "tau": 0.01},
        },
    },
}
