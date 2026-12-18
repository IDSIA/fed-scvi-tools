import json
import os
import signal
import subprocess
import time
from pathlib import Path

import optuna

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Which federation in federated_apps/training/pyproject.toml to run against, i.e.
# how many clients the simulation starts. Datasets with a different number of
# clients call set_federation() before running anything.
FEDERATION = "local-simulation"


def set_federation(name: str) -> None:
    """Pick the Flower federation used by every run from here on."""
    global FEDERATION
    FEDERATION = name


def make_log_fn(log_file: Path):
    log_file.unlink(missing_ok=True)

    def log(msg):
        print(msg)
        with open(log_file, "a") as f:
            f.write(str(msg) + "\n")

    return log


def run_flower_background(run_config: dict):
    run_config_str = " ".join(f"{k}='{v}'" for k, v in run_config.items())
    cmd = ["flwr", "run", "federated_apps/training", FEDERATION,
           "--run-config", run_config_str, "--stream"]
    return subprocess.Popen(cmd, start_new_session=True, cwd=str(_PROJECT_ROOT))


def kill_flower(process):
    """Kill the entire Flower process group, including Ray/simulation workers."""
    try:
        pgid = os.getpgid(process.pid)
        os.killpg(pgid, signal.SIGTERM)
        time.sleep(2)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def wait_for_round(expected_round, last_seen_round, process,
                   val_loss_file: Path, round_file: Path,
                   timeout=600, poll_interval=2.0):
    """Block until strategy writes a new round, or the process exits."""
    elapsed = 0
    while elapsed < timeout:
        if process.poll() is not None:
            try:
                current = int(round_file.read_text().strip())
                if current > last_seen_round:
                    return float(val_loss_file.read_text().strip())
            except (FileNotFoundError, ValueError):
                pass
            return None
        try:
            current = int(round_file.read_text().strip())
            if current > last_seen_round and current >= expected_round:
                return float(val_loss_file.read_text().strip())
        except (FileNotFoundError, ValueError):
            pass
        time.sleep(poll_interval)
        elapsed += poll_interval
    raise TimeoutError(f"Round {expected_round} not completed within {timeout}s")


def sample_params(trial, tuned_params: dict) -> dict:
    """Sample all tuned hyperparameters using Optuna's suggest API.

    Each entry in tuned_params:
        "name": ("categorical", [choices])
        "name": ("float", low, high)             # optionally: ("float", low, high, {"log": True})
        "name": ("int", low, high)
    """
    params = {}
    for name, spec in tuned_params.items():
        ptype, *args = spec
        kwargs = args.pop() if args and isinstance(args[-1], dict) else {}
        if ptype == "categorical":
            params[name] = trial.suggest_categorical(name, *args, **kwargs)
        elif ptype == "float":
            params[name] = trial.suggest_float(name, *args, **kwargs)
        elif ptype == "int":
            params[name] = trial.suggest_int(name, *args, **kwargs)
        else:
            raise ValueError(f"Unknown param type '{ptype}' for '{name}'")
    return params


def format_params(params: dict) -> str:
    parts = []
    for k, v in params.items():
        parts.append(f"{k}: {v:.2e}" if isinstance(v, float) else f"{k}: {v}")
    return ", ".join(parts)


def make_objective(
    base_run_config: dict,
    tuned_params: dict,
    num_rounds: int,
    early_stopping_patience: int,
    min_delta: float,
    val_loss_file: Path,
    round_file: Path,
    log_fn,
):
    def objective(trial):
        params = sample_params(trial, tuned_params)
        log_fn(f"\n[trial {trial.number}] trying — {format_params(params)}")

        val_loss_file.unlink(missing_ok=True)
        round_file.unlink(missing_ok=True)

        process = run_flower_background({**base_run_config, **params})

        best_val_loss = float("inf")
        patience_counter = 0
        last_seen = 0

        try:
            for round_num in range(num_rounds):
                try:
                    val_loss = wait_for_round(
                        round_num + 1, last_seen, process, val_loss_file, round_file
                    )
                except TimeoutError:
                    log_fn(f"  [trial {trial.number}] timeout at round {round_num+1} — stopping trial early")
                    break

                if val_loss is None:
                    log_fn(f"  [trial {trial.number}] Flower exited early at round {round_num}")
                    break

                last_seen = round_num + 1
                log_fn(f"  [trial {trial.number}] round {round_num+1} — val_loss: {val_loss:.4f}")

                trial.report(val_loss, round_num)
                if trial.should_prune():
                    log_fn(f"  [trial {trial.number}] Pruned at round {round_num+1}")
                    raise optuna.exceptions.TrialPruned()

                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        log_fn(f"  [trial {trial.number}] Early stopping at round {round_num+1}")
                        break

        finally:
            # Always clean up the entire Flower+Ray process group, regardless of
            # how the loop ended (natural Flower exit, our patience stop, pruning,
            # or exception). kill_flower is a no-op if the process is already dead.
            kill_flower(process)

        return best_val_loss

    return objective


def run_study(objective, n_trials: int, pruner_warmup_steps: int, tuning_rounds: int,
              log_fn) -> dict:
    """Create and run an Optuna study; return the best trial's params.

    The resource a trial consumes is federated rounds, and a round here is a
    full communication cycle over every client — far more expensive than an
    epoch in ordinary training. Hyperband is the right pruner for that: it runs
    many configurations on a small budget and promotes only the survivors,
    instead of letting each one reach the warmup before it can be stopped.

    *pruner_warmup_steps* becomes the minimum budget: no trial is stopped before
    that many rounds, which matters because FedAdam is clearly behind the others
    for the first rounds and then catches up.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=max(1, pruner_warmup_steps),
            max_resource=tuning_rounds,
            reduction_factor=3,
        ),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    log_fn("\n=== Best trial ===")
    log_fn(f"  val_loss : {best.value:.4f}")
    log_fn(f"  params   : {format_params(best.params)}")

    return best.params


#: no new round for this long means the final run is hung, not slow
FINAL_STALL_S = 15 * 60
FINAL_ATTEMPTS = 2
FINAL_POLL_S = 30


def run_final(base_run_config: dict, best_params: dict, log_fn) -> bool:
    """Run a full federated training with the given best hyperparameters.

    Supervised, because a client can hang without failing: a forked DataLoader
    worker deadlocks, the client stops replying, the server raises
    ClientDropoutError and the simulation then hangs instead of exiting. A bare
    process.wait() waited on that forever — the pancreas scANVI final run sat at
    round 217 for three days and blocked every step after it. So the run is
    killed (as a process group) when no round lands for FINAL_STALL_S, and
    retried once. Returns whether it finished; the log says which.
    """
    cfg = {**base_run_config, **best_params}
    round_file = Path(cfg["metrics_dir"]) / "current_round.txt" if cfg.get("metrics_dir") else None
    log_fn(f"\n=== Final run — {format_params(best_params)} ===")
    for attempt in range(1, FINAL_ATTEMPTS + 1):
        if round_file is not None:
            round_file.unlink(missing_ok=True)
        process = run_flower_background(cfg)
        last_round, last_progress = 0, time.time()
        stalled = False
        while process.poll() is None:
            time.sleep(FINAL_POLL_S)
            try:
                current = int(round_file.read_text().strip()) if round_file else 0
            except (OSError, ValueError):
                current = last_round
            if current != last_round:
                last_round, last_progress = current, time.time()
            elif round_file is not None and time.time() - last_progress > FINAL_STALL_S:
                stalled = True
                break
        if not stalled:
            ok = process.returncode == 0
            log_fn(f"  [final] {'done' if ok else 'FAILED'} after round {last_round} "
                   f"(exit code {process.returncode})")
            return ok
        kill_flower(process)
        log_fn(f"  [final] stalled at round {last_round} for {FINAL_STALL_S // 60} min "
               f"(attempt {attempt}/{FINAL_ATTEMPTS}) — killed")
    log_fn("  [final] FAILED: stalled on every attempt")
    return False


def run_pretuned(
    exp_root: Path,
    tag: str,
    model_name: str,
    common_cfg: dict,
    data_cfg: dict,
    final_rounds: int,
    base_extra: dict,
    best_params: dict,
    log_header: str,
    final_extra: dict | None = None,
) -> None:
    """Run a single federated training with fixed (already-tuned) hyperparameters.

    Skips the Optuna search entirely — use this for a fast run once good
    hyperparameters have already been found via `run_strategy`.
    """
    log_dir   = exp_root / tag / "logs"
    model_dir = exp_root / tag / "models"
    plot_dir  = exp_root / tag / "plots"
    for d in [log_dir, model_dir, plot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    log_fn = make_log_fn(log_dir / "pretuned_run_log.txt")
    log_fn(f"=== {log_header} ===")

    run_final(
        base_run_config={
            **common_cfg, **data_cfg,
            "num_rounds":        final_rounds,
            "output_model_path": str(model_dir / model_name),
            "loss_plot_path":    str(plot_dir  / f"{model_name}_loss.png"),
            "loss_numpy_path":   str(log_dir   / f"{model_name}_loss.npy"),
            "loss_json_path":    str(log_dir   / f"{model_name}_history.json"),
            # Without this the app falls back to its default, a path relative to
            # wherever flwr was started, and the polling files land in the repo root.
            "metrics_dir":       str(log_dir),
            **base_extra,
            **(final_extra or {}),
        },
        best_params=best_params,
        log_fn=log_fn,
    )


def run_strategy(
    exp_root: Path,
    scenario_name: str,
    data_cfg: dict,
    common_cfg: dict,
    tag: str,
    model_name: str,
    tuning_rounds: int,
    base_extra: dict,
    tuned_params: dict,
    n_trials: int,
    pruner_warmup_steps: int,
    es_patience: int,
    final_rounds: int,
    val_loss_file: Path,
    round_file: Path,
    log_header: str,
    final_extra: dict | None = None,
) -> None:
    """Run one federated strategy: Optuna tuning followed by a final full run."""
    log_dir   = exp_root / tag / "logs"
    model_dir = exp_root / tag / "models"
    plot_dir  = exp_root / tag / "plots"
    for d in [log_dir, model_dir, plot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    base = {
        **common_cfg, **data_cfg,
        "num_rounds":        tuning_rounds,
        "output_model_path": str(model_dir / f"{model_name}_tmp"),
        "loss_plot_path":    str(plot_dir  / f"{model_name}_loss.png"),
        "loss_numpy_path":   str(log_dir   / f"{model_name}_loss.npy"),
        "loss_json_path":    str(log_dir   / f"{model_name}_history_tmp.json"),
        "metrics_dir":       str(val_loss_file.parent),
        **base_extra,
    }
    log_fn = make_log_fn(log_dir / "optuna_log.txt")
    log_fn(f"=== [{scenario_name}] {log_header} ===")

    best = run_study(
        objective=make_objective(
            base_run_config=base,
            tuned_params=tuned_params,
            num_rounds=tuning_rounds,
            early_stopping_patience=es_patience,
            min_delta=1e-3,
            val_loss_file=val_loss_file,
            round_file=round_file,
            log_fn=log_fn,
        ),
        n_trials=n_trials,
        pruner_warmup_steps=pruner_warmup_steps,
        tuning_rounds=tuning_rounds,
        log_fn=log_fn,
    )
    (log_dir / "best_params.json").write_text(json.dumps(best, indent=2))
    run_final(
        base_run_config={
            **base,
            "num_rounds":        final_rounds,
            "output_model_path": str(model_dir / model_name),
            "loss_json_path":    str(log_dir   / f"{model_name}_history.json"),
            **(final_extra or {}),
        },
        best_params=best,
        log_fn=log_fn,
    )
