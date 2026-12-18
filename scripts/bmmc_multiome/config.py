"""BMMC Multiome: MultiVI on RNA + ATAC, 3 clients (one per site), s4 held out.

Feature selection happens in step1, so there is no federated preprocessing step
here and the training app reads train.h5ad / valid.h5ad directly.
"""

from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[1]


def _scenarios(scenario: str | None) -> dict[str, str]:
    data_root = _PROJECT_ROOT / "data" / "bmmc_multiome" / "data_federated"
    names = [scenario] if scenario else ["main"]
    return {name: str(data_root / name) for name in names}


DATASET = {
    "name": "bmmc_multiome",
    "federation": "local-simulation-3",        # 3 sites = 3 clients
    "scenarios": _scenarios,
    "prepare": None,                           # step1 already produced everything
    "run_config": {"train_file": "train.h5ad", "valid_file": "valid.h5ad"},
    "best_params": _HERE / "best_hyperparams.json",
}

MODELS = {
    "multivi": {
        "model_type": "multivi",
        "label": "MultiVI",
        # MultiVI takes the same latent/depth knobs as TOTALVI on this data
        "arch": {"n_latent": 20, "n_layers": 2, "n_hidden": 256, "seed": 42},
        "common": {
            "early_stopping_patience":   20,
            "early_stopping_min_rounds": 50,
            "kl_warmup_rounds":          40,
            "seed_per_round":            True,
            "adam_skip_buffers":         True,
            # no forked DataLoader workers: a fork from the Ray actor can deadlock
            # and hang the run (see client_app.py); identical numbers, 4% faster
            "dataloader_workers":        0,
        },
        "tuning_rounds": 100,
        "final_rounds": 400,
        "final_rounds_fedadam": 600,
        "es_patience": 20,
        "pruner_warmup": {"fedavg": 10, "fedprox": 10, "fedadam": 10},
        # Not tuned for MultiVI: these are the configurations that behave best for
        # TOTALVI on the sibling CITE-seq arm (same sites, same client layout), so
        # they are a starting point for a first three-strategy comparison, not a
        # result. Replace them with `--mode tuning` output when there is some.
        "pretuned": {
            "fedavg":  {"num_local_epochs": 2},
            "fedprox": {"num_local_epochs": 2, "mu": 0.1},
            "fedadam": {"num_local_epochs": 2, "eta": 0.01, "tau": 0.01},
        },
    },
}
