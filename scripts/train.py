#!/usr/bin/env python
"""Federated training, for any dataset and any architecture.

  python scripts/train.py --dataset pancreas      --model scvi
  python scripts/train.py --dataset pancreas      --model scanvi --mode pretuned --scenario demo
  python scripts/train.py --dataset bmmc_multiome --model multivi

The dataset and architecture profiles live in scripts/<dataset>/config.py; this
only resolves them and hands them to lib.train. Evaluation and plots stay per
dataset and are not part of this repository.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))

from lib.train import run  # noqa: E402


REFERENCE = "pancreas"   # the profile a dataset without one of its own falls back to


def _import(path: Path, name: str):
    sys.path.insert(0, str(path.parent))          # its own utils_*.py modules
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(dataset: str):
    """The profiles for *dataset*: its own scripts/<dataset>/config.py if it has one.

    A dataset prepared as the README describes but without a profile of its own
    runs the reference pipeline (federated preprocessing, scVI / scANVI) on its
    data — which is what `--dataset <yours>` did before the profiles existed.
    """
    config_path = _SCRIPTS / dataset / "config.py"
    if config_path.exists():
        return _import(config_path, f"{dataset}_config")

    module = _import(_SCRIPTS / REFERENCE / "config.py", f"{REFERENCE}_config")
    data_root = _SCRIPTS.parent / "data" / dataset / "data_federated"
    module.DATASET.update({
        "name": dataset,
        "scenarios": lambda scenario: {scenario or "main": str(data_root / (scenario or "main"))},
    })
    print(f"[INFO] no scripts/{dataset}/config.py — using the {REFERENCE} profile "
          f"(federated preprocessing + {'/'.join(sorted(module.MODELS))}) on data/{dataset}")
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True,
                        help="Dataset folder under scripts/ and data/")
    parser.add_argument("--model", required=True,
                        help="Architecture, as named in that dataset's config.py")
    parser.add_argument("--mode", default="tuning", choices=["tuning", "pretuned"],
                        help="Optuna search (default) or a run with the stored hyperparameters")
    parser.add_argument("--scenario", default=None,
                        help="Single scenario/split; default is the dataset's own list")
    parser.add_argument("--federation", default=None,
                        help="Override the federation, i.e. the client count "
                             "(a section of federated_apps/training/pyproject.toml)")
    parser.add_argument("--rounds", type=int, default=None,
                        help="Override the round budget — for a quick check that a new "
                             "dataset or architecture runs at all")
    parser.add_argument("--trials", type=int, default=None,
                        help="Override the number of Optuna trials per strategy (same purpose)")
    parser.add_argument("--strategies", nargs="+", default=None,
                        metavar="NAME",
                        help="run only these strategies (fedavg, fedprox, fedadam); "
                             "default is all three")
    parser.add_argument("--n-clients", type=int, default=None,
                        help="Client count for the preprocessing step; only needed when "
                             "it differs from the profile's")
    args = parser.parse_args()

    config = load_config(args.dataset)
    if args.federation:
        config.DATASET["federation"] = args.federation
    if args.n_clients:
        config.DATASET["n_clients"] = args.n_clients
    if args.rounds:
        config.MODELS[args.model].update({
            "tuning_rounds": args.rounds,
            "final_rounds": args.rounds,
            "final_rounds_fedadam": args.rounds,
        })
        print(f"[INFO] round budget overridden to {args.rounds} — this is a check, not a run")
    if args.trials:
        model = config.MODELS[args.model]
        model["strategies"] = {key: {**model.get("strategies", {}).get(key, {}),
                                     "n_trials": args.trials}
                               for key in ("fedavg", "fedprox", "fedadam")}
        print(f"[INFO] trials per strategy overridden to {args.trials}")
    if args.strategies:
        config.MODELS[args.model]["only_strategies"] = set(args.strategies)
        print(f"[INFO] only these strategies: {sorted(args.strategies)}")
    if args.model not in config.MODELS:
        raise SystemExit(f"dataset {args.dataset!r} has no model {args.model!r}; "
                         f"available: {sorted(config.MODELS)}")

    run(dataset=config.DATASET, model=config.MODELS[args.model],
        mode=args.mode, scenario=args.scenario)


if __name__ == "__main__":
    main()
