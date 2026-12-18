"""Custom Flower strategies for FedSCVI.

Class hierarchy
---------------
_SaveModelPlotLossesMixin   — saves model, tracks/plots train & val loss
_EarlyStoppingMixin         — early stopping on top of any base strategy
_ServerAdamMixin            — server-side Adam update (FedAdam pseudo-gradient)

Concrete classes
----------------
FedAvgSaveModelPlotLosses                   (_SaveModelPlotLossesMixin, FedAvg)
FedAvgSaveModelPlotLossesEarlyStopping      (_EarlyStoppingMixin, FedAvgSaveModelPlotLosses)
FedAdamSaveModelPlotLosses                  (_SaveModelPlotLossesMixin, _ServerAdamMixin, FedAvg)
FedAdamSaveModelPlotLossesEarlyStopping     (_EarlyStoppingMixin, FedAdamSaveModelPlotLosses)

All strategies override the same two Flower hooks:
  aggregate_train(server_round, replies)   — after local training
  aggregate_evaluate(server_round, replies) — after client evaluation
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from flwr.app import ArrayRecord
from flwr.serverapp.strategy import FedAvg
from pathlib import Path

from app.secagg import SecureAggregationMixin


# ─────────────────────────────────────────────────────────────────────────────
# Mixin 1: save model + track/plot losses
# ─────────────────────────────────────────────────────────────────────────────

class ClientDropoutError(RuntimeError):
    """Raised when fewer clients reply than in earlier rounds (e.g. an actor was killed)."""


class _SaveModelPlotLossesMixin:

    def __init__(
        self,
        *,
        num_rounds: int,
        on_final_arrays,
        loss_history_path: str | None = "./model_federated/global_loss.csv",
        loss_plot_path: str = "./model_federated/global_loss.png",
        loss_numpy_path: str | None = "./model_federated/global_loss.npy",
        loss_json_path: str | None = None,
        metrics_dir: str = "optuna_metrics",
        checkpoint_every: int = 0,
        checkpoint_saver=None,
        checkpoint_path_prefix: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._num_rounds = int(num_rounds)
        self._on_final_arrays = on_final_arrays
        self._checkpoint_every = int(checkpoint_every)
        self._checkpoint_saver = checkpoint_saver
        self._checkpoint_path_prefix = checkpoint_path_prefix
        self.loss_history_path = loss_history_path
        self.loss_plot_path = loss_plot_path
        self.loss_numpy_path = loss_numpy_path
        self.loss_json_path = loss_json_path
        self._metrics_dir = metrics_dir

        os.makedirs(os.path.dirname(self.loss_plot_path) or ".", exist_ok=True)

        if self.loss_history_path is not None:
            os.makedirs(os.path.dirname(self.loss_history_path) or ".", exist_ok=True)
            with open(self.loss_history_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=[
                    "round", "global_weighted_train_loss", "global_weighted_valid_loss",
                ]).writeheader()

        if self.loss_numpy_path is not None:
            os.makedirs(os.path.dirname(self.loss_numpy_path) or ".", exist_ok=True)

        self._mpl_ready = False
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt  # noqa: F401
            self._mpl_ready = True
        except Exception as e:
            print(f"[WARN] Matplotlib not available: {e}")

        self._history = {"rounds": [], "train": [], "valid": []}
        # Per-round diagnostics: loss decomposition, KL weight, surviving replies
        self._diagnostics = {
            "kl_weight": [], "n_train_replies": [], "n_eval_replies": [], "components_validation": {},
        }
        self._per_client: dict[str, dict[str, list]] = {}
        self._pending_train = {"kl_weight": None, "n_train_replies": None}
        self._max_train_replies = 0

    def _append_loss(
        self, rnd: int, train_value: float, valid_value: float, diagnostics: dict | None = None
    ) -> None:
        self._history["rounds"].append(int(rnd))
        self._history["train"].append(float(train_value))
        self._history["valid"].append(float(valid_value))

        if diagnostics is not None:
            for key in ("kl_weight", "n_train_replies", "n_eval_replies"):
                self._diagnostics[key].append(diagnostics.get(key))
            for key, value in diagnostics["components"].items():
                self._diagnostics["components_validation"].setdefault(key, []).append(value)

        if self.loss_history_path is not None:
            try:
                with open(self.loss_history_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=[
                        "round", "global_weighted_train_loss", "global_weighted_valid_loss",
                    ]).writerow({
                        "round": int(rnd),
                        "global_weighted_train_loss": float(train_value),
                        "global_weighted_valid_loss": float(valid_value),
                    })
            except Exception as e:
                print(f"[WARN] Could not write loss history: {e}")

        if self.loss_json_path is not None:
            try:
                with open(self.loss_json_path, "w") as f:
                    json.dump({
                        "elbo_train":      list(self._history["train"]),
                        "elbo_validation": list(self._history["valid"]),
                        **self._diagnostics,
                        "per_client":      self._per_client,
                    }, f)
            except Exception as e:
                print(f"[WARN] Could not write loss JSON: {e}")

    def _update_plot(self) -> None:
        if not self._mpl_ready:
            return
        try:
            import matplotlib.pyplot as plt
            rounds = list(self._history["rounds"])
            train  = list(self._history["train"])
            valid  = list(self._history["valid"])
            if not rounds:
                return
            plt.figure()
            plt.plot(rounds, train, marker="o", label="Train loss")
            plt.plot(rounds, valid, marker="o", label="Validation loss")
            plt.xlabel("Round")
            plt.ylabel("Global weighted loss")
            plt.title("Federated train vs validation loss")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(self.loss_plot_path, dpi=150)
            plt.close()
            print(f"[INFO] Updated loss plot at {self.loss_plot_path}")
            if self.loss_numpy_path is not None:
                np.save(self.loss_numpy_path, np.array([rounds, train, valid]))
        except Exception as e:
            print(f"[WARN] Could not update loss plot: {e}")

    def aggregate_train(self, server_round: int, replies):
        replies = list(replies)
        aggregated_arrays, aggregated_metrics = super().aggregate_train(server_round, replies)

        n_train_replies = sum(1 for r in replies if r.has_content())
        # A client that stops replying (usually an actor killed for memory
        # pressure) silently turns the run into a smaller federation, so stop
        # instead of training for hours on partial data.
        if n_train_replies < self._max_train_replies:
            raise ClientDropoutError(
                f"round {server_round}: {n_train_replies} clients replied, "
                f"{self._max_train_replies} in earlier rounds"
            )
        self._max_train_replies = max(self._max_train_replies, n_train_replies)

        self._pending_train = {
            "n_train_replies": n_train_replies,
            "kl_weight": (
                float(aggregated_metrics["kl_weight"])
                if aggregated_metrics is not None and "kl_weight" in aggregated_metrics
                else None
            ),
        }

        if (
            aggregated_arrays is not None
            and self._checkpoint_every > 0
            and int(server_round) % self._checkpoint_every == 0
            and int(server_round) < self._num_rounds
        ):
            path = f"{self._checkpoint_path_prefix}_round{int(server_round):04d}"
            try:
                self._checkpoint_saver(aggregated_arrays, path)
            except Exception as e:
                print(f"[WARN] Failed saving checkpoint at round {server_round}: {e}")

        if aggregated_arrays is not None and int(server_round) >= self._num_rounds:
            try:
                self._on_final_arrays(aggregated_arrays)
            except Exception as e:
                print(f"[WARN] Failed saving on final round: {e}")

        return aggregated_arrays, aggregated_metrics

    def aggregate_evaluate(self, server_round: int, replies):
        replies = list(replies)
        aggregated_metrics = super().aggregate_evaluate(server_round, replies)

        total_examples = 0
        train_weighted_sum = 0.0
        valid_weighted_sum = 0.0
        have_train = have_valid = False
        n_eval_replies = 0
        component_sums: dict[str, float] = {}

        for reply_msg in replies:
            if not reply_msg.has_content():
                continue
            msg_metrics = reply_msg.content.get("metrics")
            if msg_metrics is None:
                continue
            try:
                n_i = int(msg_metrics["num-examples"])
            except (KeyError, TypeError):
                n_i = 0
            if n_i <= 0:
                continue
            n_eval_replies += 1
            total_examples += n_i

            # valid_recon, valid_kl and per-modality reconstruction terms
            for key in msg_metrics.keys():
                if key.startswith("valid_") and key != "valid_loss":
                    name = key[len("valid_"):]
                    component_sums[name] = component_sums.get(name, 0.0) + float(msg_metrics[key]) * n_i

            if "client_id" in msg_metrics:
                entry = self._per_client.setdefault(str(int(msg_metrics["client_id"])), {"rounds": []})
                entry["rounds"].append(int(server_round))
                for key in msg_metrics.keys():
                    if key not in ("num-examples", "client_id", "eval_loss"):
                        entry.setdefault(key, []).append(float(msg_metrics[key]))
            try:
                train_weighted_sum += float(msg_metrics["train_loss"]) * n_i
                have_train = True
            except (KeyError, TypeError):
                pass
            try:
                valid_weighted_sum += float(msg_metrics["eval_loss"]) * n_i
                have_valid = True
            except (KeyError, TypeError):
                try:
                    valid_weighted_sum += float(msg_metrics["valid_loss"]) * n_i
                    have_valid = True
                except (KeyError, TypeError):
                    pass

        tr = train_weighted_sum / total_examples if have_train and total_examples > 0 else None
        va = valid_weighted_sum / total_examples if have_valid and total_examples > 0 else None

        if tr is not None or va is not None:
            tr = float(tr) if tr is not None else float("nan")
            va = float(va) if va is not None else float("nan")
            components = {k: s / total_examples for k, s in component_sums.items()}
            diagnostics = {
                **self._pending_train,
                "n_eval_replies": n_eval_replies,
                "components": components,
            }
            kl_w = diagnostics["kl_weight"]
            print(
                f"[INFO] Round {server_round}: train={tr:.6f} | valid={va:.6f} | "
                f"recon={components.get('recon', float('nan')):.2f} "
                f"kl={components.get('kl', float('nan')):.2f} | "
                f"kl_weight={'n/a' if kl_w is None else f'{kl_w:.4f}'} | "
                f"replies train/eval={diagnostics['n_train_replies']}/{n_eval_replies}"
            )
            self._append_loss(server_round, tr, va, diagnostics)
            self._update_plot()
            # validation_loss.txt / current_round.txt are written by the early
            # stopping mixin, which is the one that knows the round is complete.

        return aggregated_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Mixin 2: server-side Adam update (FedAdam)
# ─────────────────────────────────────────────────────────────────────────────

class _ServerAdamMixin:
    """Applies server-side Adam on the pseudo-gradient after FedAvg aggregation."""

    def __init__(
        self,
        *,
        eta: float = 1e-3,
        beta_1: float = 0.9,
        beta_2: float = 0.99,
        tau: float = 1e-9,
        adam_param_mask: list[bool] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # True for trainable parameters, False for buffers (e.g. BatchNorm running
        # stats), which are statistics and take the plain FedAvg value.
        # None applies Adam to every entry (legacy behaviour).
        self._adam_param_mask = adam_param_mask
        self._adam_eta    = eta
        self._adam_beta1  = beta_1
        self._adam_beta2  = beta_2
        self._adam_tau    = tau
        self._adam_m      = None
        self._adam_v      = None
        self._adam_t      = 0
        self._adam_global = None  # current global weights (x_t)

    def aggregate_train(self, server_round: int, replies):
        aggregated_arrays, aggregated_metrics = super().aggregate_train(server_round, replies)

        if aggregated_arrays is None:
            return aggregated_arrays, aggregated_metrics

        x_agg = aggregated_arrays.to_numpy_ndarrays()

        if self._adam_global is None:
            # Round 1: initialise state, pass FedAvg result through unchanged
            self._adam_global = x_agg
            self._adam_m = [np.zeros_like(w) for w in x_agg]
            self._adam_v = [np.zeros_like(w) for w in x_agg]
            return aggregated_arrays, aggregated_metrics

        # Pseudo-gradient: direction from current global toward FedAvg result
        delta = [agg - cur for agg, cur in zip(x_agg, self._adam_global)]

        self._adam_t += 1
        t = self._adam_t
        b1, b2, eta, tau = self._adam_beta1, self._adam_beta2, self._adam_eta, self._adam_tau

        self._adam_m = [b1 * m + (1 - b1) * g       for m, g in zip(self._adam_m, delta)]
        self._adam_v = [b2 * v + (1 - b2) * g ** 2  for v, g in zip(self._adam_v, delta)]

        m_hat = [m / (1 - b1 ** t) for m in self._adam_m]
        v_hat = [v / (1 - b2 ** t) for v in self._adam_v]

        # np.asarray guards against 0-d parameters (e.g. scalar model buffers):
        # elementwise arithmetic on a 0-d ndarray collapses to a plain numpy
        # scalar (numpy.float64), which ArrayRecord rejects — it requires
        # every element to be an np.ndarray, even if 0-dimensional.
        mask = self._adam_param_mask or [True] * len(x_agg)
        self._adam_global = [
            np.asarray(cur + eta * mh / (np.sqrt(vh) + tau)) if is_param else agg
            for cur, mh, vh, agg, is_param in zip(self._adam_global, m_hat, v_hat, x_agg, mask)
        ]

        return ArrayRecord(numpy_ndarrays=self._adam_global), aggregated_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Mixin 3: early stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopException(Exception):
    """Raised internally to stop Flower training early."""
    pass


class _EarlyStoppingMixin:

    def __init__(
        self,
        *,
        early_stopping_patience: int = 3,
        early_stopping_min_delta: float = 1.0,
        early_stopping_min_rounds: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._es_patience   = int(early_stopping_patience)
        self._es_min_delta  = float(early_stopping_min_delta)
        self._es_min_rounds = int(early_stopping_min_rounds)
        self._es_best_valid_loss: float | None = None
        self._es_wait = 0
        self._es_best_arrays:   ArrayRecord | None = None
        self._es_latest_arrays: ArrayRecord | None = None
        self._es_stopped    = False
        self._es_stop_round: int | None = None

    def _check_early_stopping(self, server_round: int, valid_loss: float,
                               latest_arrays: ArrayRecord | None) -> None:
        if self._es_patience <= 0 or self._es_stopped:
            return

        # The best model is tracked from round 1: a warmup round can well hold
        # the minimum, and saving a later, worse model instead would be wrong.
        improved = (
            self._es_best_valid_loss is None
            or valid_loss < self._es_best_valid_loss - self._es_min_delta
        )
        if improved:
            self._es_best_valid_loss = valid_loss
            self._es_wait = 0
            if latest_arrays is not None:
                self._es_best_arrays = latest_arrays
            print(f"[EARLY STOP] Round {server_round}: new best = {valid_loss:.6f}")
            return

        # Warmup only postpones stopping, it does not skip the bookkeeping above.
        if server_round < self._es_min_rounds:
            print(f"[EARLY STOP] Round {server_round}: warmup ({server_round}/{self._es_min_rounds})")
            return

        self._es_wait += 1
        print(f"[EARLY STOP] Round {server_round}: no improvement "
              f"{self._es_wait}/{self._es_patience} "
              f"(best={self._es_best_valid_loss:.6f}, current={valid_loss:.6f})")

        if self._es_wait >= self._es_patience:
            self._es_stopped    = True
            self._es_stop_round = server_round
            print(f"[EARLY STOP] Triggered at round {server_round}")
            if self._es_best_arrays is not None:
                try:
                    self._on_final_arrays(self._es_best_arrays)
                    print("[EARLY STOP] Saved best model.")
                except Exception as e:
                    print(f"[WARN] Failed saving best model: {e}")
            raise EarlyStopException()

    def aggregate_train(self, server_round: int, replies):
        aggregated_arrays, aggregated_metrics = super().aggregate_train(server_round, replies)
        if aggregated_arrays is not None:
            self._es_latest_arrays = aggregated_arrays
        return aggregated_arrays, aggregated_metrics

    def aggregate_evaluate(self, server_round: int, replies):
        aggregated_metrics = super().aggregate_evaluate(server_round, replies)

        valid_losses = self._history["valid"]
        if not valid_losses:
            return aggregated_metrics

        latest_valid_loss = float(valid_losses[-1])

        # Polled by the Optuna driver to prune a trial while it runs
        metrics_dir = Path(getattr(self, "_metrics_dir", "optuna_metrics"))
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / "validation_loss.txt").write_text(str(latest_valid_loss))
        (metrics_dir / "current_round.txt").write_text(str(server_round))

        if np.isnan(latest_valid_loss):
            print(f"[WARN] Round {server_round}: val_loss is NaN — skipping early stopping")
            return aggregated_metrics

        self._check_early_stopping(server_round, latest_valid_loss, self._es_latest_arrays)

        return aggregated_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Concrete strategies
# ─────────────────────────────────────────────────────────────────────────────

class FedAvgSaveModelPlotLosses(_SaveModelPlotLossesMixin, FedAvg):
    pass


class FedAvgSaveModelPlotLossesEarlyStopping(_EarlyStoppingMixin, FedAvgSaveModelPlotLosses):
    pass


class FedAdamSaveModelPlotLosses(_SaveModelPlotLossesMixin, _ServerAdamMixin, FedAvg):
    pass


class FedAdamSaveModelPlotLossesEarlyStopping(_EarlyStoppingMixin, FedAdamSaveModelPlotLosses):
    pass


# ─────────────────────────────────────────────────────────────────────────────
# The same strategies, with the training half of each round under SecAgg+
#
# The mixin comes first so that its start() is the one that runs; with
# secagg=None it defers to the strategy underneath and nothing changes.
# ─────────────────────────────────────────────────────────────────────────────

class FedAvgSecure(SecureAggregationMixin, FedAvgSaveModelPlotLossesEarlyStopping):
    pass


class FedAdamSecure(SecureAggregationMixin, FedAdamSaveModelPlotLossesEarlyStopping):
    pass
