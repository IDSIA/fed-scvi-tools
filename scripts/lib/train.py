"""One federated training driver for every architecture.

What differs between scVI, scANVI, TOTALVI and MultiVI is the architecture
arguments and how long things run — the federated loop, the Optuna search and
the bookkeeping around them are the same. So each dataset contributes a profile
(where its data is, how many clients, what has to happen before training) and
each architecture contributes a profile (which model, which hyperparameters to
search over), and this module runs the combination.

Profiles live in ``scripts/<dataset>/config.py``; ``scripts/train.py`` is the
entry point. Metrics and plots stay per dataset, because those genuinely differ.

A dataset profile:
    name         str                     folder under data/ and experiments/
    federation   str                     federation in the training app's pyproject
                                         (i.e. how many clients the simulation starts)
    scenarios    dict[str, str] | callable(scenario|None) -> dict[str, str]
                                         scenario name -> data folder
    run_config   dict                    extra run-config keys (file names, ...)
    prepare      callable(name, dir)|None hook run before training a scenario

An architecture profile:
    model_type   str                     the app's model_type value
    label        str                     for logs
    arch         dict                    architecture run-config keys
    common       dict                    run-config shared by every strategy
    tuning_rounds / final_rounds / final_rounds_fedadam  int
    es_patience  int                     early stopping inside a tuning trial
    pruner_warmup dict[str, int]         per strategy, Optuna pruner warmup
    strategies   dict                    optional override of the search spaces
    pretuned     dict[str, dict]         per strategy, the hyperparameters --mode
                                         pretuned uses instead of searching
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from lib.tuning import run_pretuned, run_strategy, set_federation

# The search spaces are a property of the federated strategies, not of the
# architecture, so they are shared; a model profile can still override them.
DEFAULT_STRATEGIES: dict[str, dict[str, Any]] = {
    "fedavg": dict(
        label="FedAvg",
        base_extra={"mu": 0.0},
        tuned_params={"num_local_epochs": ("categorical", [1, 2, 3, 4, 5])},
        n_trials=20,
        tuned_desc="num_local_epochs",
    ),
    "fedprox": dict(
        label="FedProx",
        base_extra={},
        tuned_params={
            "num_local_epochs": ("categorical", [1, 2, 3, 4, 5]),
            "mu":               ("categorical", [0.001, 0.01, 0.05, 0.1]),
        },
        n_trials=30,
        tuned_desc="num_local_epochs + mu",
    ),
    "fedadam": dict(
        label="FedAdam",
        base_extra={"strategy_type": "fedadam", "mu": 0.0, "beta_1": 0.9, "beta_2": 0.99},
        tuned_params={
            "num_local_epochs": ("categorical", [1, 2, 3, 4, 5]),
            "eta":              ("categorical", [0.001, 0.003, 0.01, 0.03]),
            "tau":              ("categorical", [0.001, 0.01, 0.1]),
        },
        n_trials=40,
        final_extra={"early_stopping_patience": 40},
        tuned_desc="num_local_epochs + eta + tau",
    ),
}


def strategies(model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The strategy specs for *model*, defaults merged with its overrides.

    ``only_strategies`` narrows the set — a short check of one strategy rather
    than all three, without editing the profile.
    """
    only = model.get("only_strategies")
    out = {}
    for key, spec in DEFAULT_STRATEGIES.items():
        if only and key not in only:
            continue
        out[key] = {**spec, **model.get("strategies", {}).get(key, {})}
    if only and not out:
        raise SystemExit(f"no strategy among {sorted(only)}; "
                         f"available: {sorted(DEFAULT_STRATEGIES)}")
    return out


def _final_rounds(model: dict[str, Any], key: str) -> int:
    if key == "fedadam" and "final_rounds_fedadam" in model:
        return int(model["final_rounds_fedadam"])
    return int(model["final_rounds"])


def _run_config(dataset: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """Run-config shared by every strategy of this dataset/architecture pair."""
    return {
        "model_type": model["model_type"],
        **model.get("arch", {}),
        **model.get("common", {}),
        **dataset.get("run_config", {}),
    }


def scenarios_of(dataset: dict[str, Any], scenario: str | None) -> dict[str, str]:
    spec = dataset["scenarios"]
    return spec(scenario) if callable(spec) else (
        {scenario: spec[scenario]} if scenario else dict(spec))


def run(
    dataset: dict[str, Any],
    model: dict[str, Any],
    mode: str = "tuning",
    scenario: str | None = None,
    project_root: Path | None = None,
) -> None:
    """Train *model* on *dataset*, either with an Optuna search or pre-tuned values."""
    if mode not in ("tuning", "pretuned"):
        raise ValueError(f"mode must be 'tuning' or 'pretuned', got {mode!r}")

    project_root = project_root or Path(__file__).resolve().parents[2]
    set_federation(dataset.get("federation", "local-simulation"))

    model_name = f"fed_{model['model_type']}"
    specs = strategies(model)
    common_cfg = _run_config(dataset, model)
    prepare: Callable[[str, str], None] | None = dataset.get("prepare")

    pretuned = model.get("pretuned", {})
    if mode == "pretuned" and not pretuned:
        raise SystemExit(
            f"no pre-tuned hyperparameters for {model['model_type']!r} on "
            f"{dataset['name']!r}: add a 'pretuned' entry to its profile, or run "
            f"`--mode tuning` first")

    suffix = "tuning" if mode == "tuning" else "pretuned"

    for scenario_name, data_dir in scenarios_of(dataset, scenario).items():
        exp_root = project_root / "experiments" / dataset["name"] / scenario_name
        tags = {key: f"{model['model_type']}_{key}_{suffix}" for key in specs}

        if all((exp_root / tag / "logs" / f"{model_name}_history.json").exists()
               for tag in tags.values()):
            print(f"\n[SKIP] {scenario_name} — all final runs already complete")
            continue

        if not Path(data_dir).is_dir():
            raise SystemExit(
                f"{data_dir} does not exist — arrange the data as the README describes "
                f"('Using the framework with your own dataset'), or pass --scenario")

        if prepare is not None:
            prepare(scenario_name, data_dir)

        data_cfg = {
            "client_folder_path": f"{data_dir}/data_client_{{partition_id}}",
            "server_folder_path": f"{data_dir}/data_server",
        }

        print(f"\n{'='*60}\n  {model['label']} — {dataset['name']} / {scenario_name}"
              f" ({'Optuna search' if mode == 'tuning' else 'pre-tuned'})\n{'='*60}")

        for key, spec in specs.items():
            header = f"{model['label']} {spec['label']}"
            if mode == "tuning":
                # One metrics folder per architecture: models tuned in parallel
                # would otherwise poll each other's validation-loss file.
                metrics_dir = Path(f"/tmp/optuna_metrics_{model['model_type']}")
                metrics_dir.mkdir(parents=True, exist_ok=True)
                run_strategy(
                    exp_root=exp_root,
                    scenario_name=scenario_name,
                    data_cfg=data_cfg,
                    common_cfg=common_cfg,
                    model_name=model_name,
                    tuning_rounds=int(model["tuning_rounds"]),
                    val_loss_file=metrics_dir / "validation_loss.txt",
                    round_file=metrics_dir / "current_round.txt",
                    tag=tags[key],
                    base_extra=spec["base_extra"],
                    tuned_params=spec["tuned_params"],
                    n_trials=int(spec["n_trials"]),
                    pruner_warmup_steps=int(model["pruner_warmup"][key]),
                    es_patience=int(model["es_patience"]),
                    final_rounds=_final_rounds(model, key),
                    final_extra=spec.get("final_extra"),
                    log_header=f"{header} — tuning {spec['tuned_desc']}",
                )
            else:
                if key not in pretuned:
                    raise SystemExit(
                        f"no pre-tuned hyperparameters for strategy {key!r}; "
                        f"the profile has: {sorted(pretuned)}")
                run_pretuned(
                    exp_root=exp_root,
                    tag=tags[key],
                    model_name=model_name,
                    common_cfg=common_cfg,
                    data_cfg=data_cfg,
                    final_rounds=_final_rounds(model, key),
                    base_extra=spec["base_extra"],
                    best_params=pretuned[key],
                    log_header=f"{header} — run with pre-tuned hyperparameters",
                    final_extra=spec.get("final_extra"),
                )
