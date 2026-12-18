"""Fed-scvi-tools: the ClientApp — local training and evaluation on one partition."""

import gc

import scvi
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from lightning.pytorch.callbacks import Callback

from app.registry import get_architecture
from app.secagg_mod import secagg_mod
from app.task_general import load_client_state
from app.task_utils import (
    config_bool,
    config_float,
    config_int,
    get_loss,
    get_weights,
    kl_weight_for_round,
    release_manager_store,
    set_weights,
)

# Use higher precision matrix multiplications when possible
torch.set_float32_matmul_precision("high")

# The mod is transparent when the run does not use secure aggregation, so it can
# be installed once here and switched on with `use_secagg` in the run config.
app = ClientApp(mods=[secagg_mod])


# ---------------------------------------------------------------------
# FedProx proximal term callback
# ---------------------------------------------------------------------

class FedProxCallback(Callback):
    """
    Adds the FedProx proximal term (mu/2) * ||w - w_global||² to the
    gradient before each optimizer step, without modifying scVI internals.
    Set mu=0.0 to fall back to standard FedAvg behavior.
    """

    def __init__(self, global_params: list, mu: float):
        self.global_params = global_params
        self.mu = mu

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if self.mu == 0.0:
            return
        prox_term = sum(
            (w - w_g.to(w.device)).norm(2) ** 2
            for w, w_g in zip(pl_module.parameters(), self.global_params)
        )
        ((self.mu / 2) * prox_term).backward()


def _cleanup(model, *objects):
    """Release the model's scvi-tools registries, then CPU/GPU memory."""
    release_manager_store(model)
    del model
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------
# Training endpoint
# ---------------------------------------------------------------------

@app.train()
def train(msg: Message, context: Context) -> Message:
    """
    Run one round of local client training.

    Flower server sends:
      - current global model weights
      - training config (num_local_epochs)

    Client returns:
      - updated local model weights
      - number of local training examples
    """
    config = context.run_config
    model_type = config["model_type"]
    arch = get_architecture(model_type)

    client_id, adata_local_train, _, scvi_tools_model = load_client_state(context, model_type)

    num_local_epochs = int(msg.content["config"]["num_local_epochs"])
    server_round = int(msg.content["config"]["server-round"])
    mu = config_float(config, "mu", 0.0)  # 0.0 = standard FedAvg

    # Model creation resets the seed to the same value every round, which fixes
    # the local train/val split and the minibatch order across rounds.
    seed = None
    if config_bool(config, "seed_per_round", False):
        seed = config_int(config, "seed", 42) + 1000 * server_round + int(client_id)
        scvi.settings.seed = seed

    kl_weight = kl_weight_for_round(config_int(config, "kl_warmup_rounds", -1), server_round)
    local_kwargs = arch.train_kwargs(
        kl_weight=kl_weight, client_lr=config_float(config, "client_lr", 0.0)
    )

    set_weights(scvi_tools_model, msg.content["arrays"].to_numpy_ndarrays())

    # Snapshot global weights for the proximal term before local training
    global_params = [p.clone().detach() for p in scvi_tools_model.module.parameters()]

    # early_stopping=False: the client trains for a fixed number of local epochs,
    # global early stopping is handled by the server strategy.
    scvi_tools_model.train(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        max_epochs=num_local_epochs,
        early_stopping=False,
        callbacks=[FedProxCallback(global_params, mu=mu)],
        # DataLoader workers are forked from the Ray actor, which runs dozens of
        # threads (CUDA, Ray, gRPC). A fork can copy a lock held by another thread
        # at that instant, and the child then waits on it forever: the client
        # never replies, the round waits out Flower's timeout, and the run hangs.
        # Observed on every one of four hung runs — one actor, its workers alive,
        # one of them in futex_wait. With workers the client forks on every epoch
        # of every round, hundreds of times per run, which is why it is sporadic.
        # 0 loads in the actor's own thread and cannot deadlock this way.
        datasplitter_kwargs={"num_workers": config_int(config, "dataloader_workers", 4)},
        log_every_n_steps=1,
        **local_kwargs,
    )

    # Read back what the training plan actually used (KL weight at the last step)
    training_plan = scvi_tools_model.trainer.lightning_module
    effective_kl_weight = float(training_plan.kl_weight)
    print(
        f"[CLIENT {client_id}] round {server_round}: kl_weight={effective_kl_weight:.4f} "
        f"(requested={kl_weight}) lr={training_plan.lr} seed={seed if seed is not None else 'fixed'}"
    )

    updated_weights = get_weights(scvi_tools_model)

    content = RecordDict(
        {
            "arrays": ArrayRecord(numpy_ndarrays=updated_weights),
            "metrics": MetricRecord(
                {
                    "num-examples": int(adata_local_train.n_obs),
                    "kl_weight": effective_kl_weight,
                }
            ),
        }
    )

    _cleanup(scvi_tools_model, adata_local_train, updated_weights, global_params)

    return Message(content=content, reply_to=msg)


# ---------------------------------------------------------------------
# Evaluation endpoint
# ---------------------------------------------------------------------

@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """
    Evaluate the current global model on local client data.

    The server sends global weights; the client returns train and validation
    loss (negative ELBO, lower is better) plus its decomposition.
    """
    model_type = context.run_config["model_type"]

    client_id, adata_local_train, adata_local_valid, scvi_tools_model = load_client_state(
        context, model_type
    )

    set_weights(scvi_tools_model, msg.content["arrays"].to_numpy_ndarrays())
    # A freshly built model is in train mode, and neither get_elbo nor
    # get_reconstruction_error switches it: every metric below used to be
    # computed with dropout active. Eval mode for the whole handler keeps the
    # loss deterministic and its reconstruction/KL split consistent.
    scvi_tools_model.module.eval()

    print(f"Client ID: {client_id} | Local valid data shape: {adata_local_valid.shape}")

    train_loss = get_loss(scvi_tools_model, adata_local_train)
    valid_loss = get_loss(scvi_tools_model, adata_local_valid)

    # Split the validation -ELBO into reconstruction and KL (= -ELBO - reconstruction).
    # Multimodal models report one reconstruction term per modality.
    recon_components = {
        k: float(v) for k, v in scvi_tools_model.get_reconstruction_error(adata_local_valid).items()
    }
    valid_recon = sum(recon_components.values())

    metrics = {
        "num-examples": int(adata_local_valid.n_obs),
        "train_loss": float(train_loss),
        "valid_loss": float(valid_loss),
        "eval_loss": float(valid_loss),
        "valid_recon": valid_recon,
        "valid_kl": float(valid_loss) - valid_recon,
        "client_id": int(client_id),
    }
    if len(recon_components) > 1:
        metrics.update({f"valid_{k}": v for k, v in recon_components.items()})

    content = RecordDict({"metrics": MetricRecord(metrics)})

    _cleanup(scvi_tools_model, adata_local_train, adata_local_valid)

    return Message(content=content, reply_to=msg)
