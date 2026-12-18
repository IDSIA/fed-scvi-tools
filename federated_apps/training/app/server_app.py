"""Fed-scvi-tools: the ServerApp — builds the global model and runs the strategy."""

from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp

from app.custom_strategy import (
    EarlyStopException,
    FedAdamSaveModelPlotLossesEarlyStopping,
    FedAdamSecure,
    FedAvgSaveModelPlotLossesEarlyStopping,
    FedAvgSecure,
)
from app.task_general import create_initial_model, make_arrays_saver, make_on_final_arrays
from app.task_utils import config_bool, config_float, config_int, get_weights, set_weights

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    config = context.run_config

    # ============================================================
    # 1. Read configuration parameters
    # ============================================================

    model_type = config["model_type"]

    num_rounds = config_int(config, "num_rounds", 3)
    num_local_epochs = config_int(config, "num_local_epochs", 1)
    early_stopping_patience   = config_int(config, "early_stopping_patience", 0)
    early_stopping_min_delta  = config_float(config, "early_stopping_min_delta", 0.0)
    early_stopping_min_rounds = config_int(config, "early_stopping_min_rounds", 1)

    strategy_type = config.get("strategy_type", "fedavg")
    eta    = config_float(config, "eta",    1e-3)
    beta_1 = config_float(config, "beta_1", 0.9)
    beta_2 = config_float(config, "beta_2", 0.99)
    tau    = config_float(config, "tau",    1e-9)
    adam_skip_buffers = config_bool(config, "adam_skip_buffers", False)

    # Secure aggregation: the updates are masked so the server only ever sees
    # their sum. See federated_apps/secagg_check for what it costs in precision.
    use_secagg = config_bool(config, "use_secagg", False)
    secagg = None
    if use_secagg:
        secagg = {
            "num_shares": config_int(config, "num_shares", 3),
            "reconstruction_threshold": config_int(config, "reconstruction_threshold", 2),
        }
        strategy_kwargs_secagg = {"secagg": secagg, "context": context}
        print(f"[INFO] SecAgg+ enabled: {secagg}")
    else:
        strategy_kwargs_secagg = {}

    output_model_file_path = config["output_model_path"]
    loss_plot_path  = config.get("loss_plot_path", "loss_plot.png")
    loss_numpy_path = config.get("loss_numpy_path") or None
    loss_json_path  = config.get("loss_json_path") or (
        output_model_file_path.rstrip("/") + "_history.json")
    metrics_dir     = config.get("metrics_dir", "optuna_metrics")
    checkpoint_every = config_int(config, "checkpoint_every", 0)

    # ============================================================
    # 2. Build the initial global model
    # ============================================================

    scvi_tools_model = create_initial_model(context, model_type)
    initial_arrays = ArrayRecord(numpy_ndarrays=get_weights(scvi_tools_model))

    # ============================================================
    # 3. Strategy selection
    # ============================================================

    on_final = make_on_final_arrays(
        model=scvi_tools_model,
        set_weights=set_weights,
        save_path=output_model_file_path,
    )

    strategy_kwargs = dict(
        num_rounds=num_rounds,
        on_final_arrays=on_final,
        fraction_train=1.0,
        fraction_evaluate=1.0,
        weighted_by_key="num-examples",
        loss_history_path=None,
        loss_plot_path=loss_plot_path,
        loss_numpy_path=loss_numpy_path,
        loss_json_path=loss_json_path,
        metrics_dir=metrics_dir,
        checkpoint_every=checkpoint_every,
        checkpoint_saver=make_arrays_saver(scvi_tools_model, set_weights),
        checkpoint_path_prefix=output_model_file_path.rstrip("/"),
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        early_stopping_min_rounds=early_stopping_min_rounds,
    )

    if strategy_type == "fedadam":
        adam_param_mask = None
        if adam_skip_buffers:
            # Same order as get_weights(): state_dict entries
            param_names = {name for name, _ in scvi_tools_model.module.named_parameters()}
            adam_param_mask = [key in param_names for key in scvi_tools_model.module.state_dict()]
        print(
            f"[INFO] Strategy: FedAdam (eta={eta}, beta_1={beta_1}, beta_2={beta_2}, tau={tau}, "
            f"buffers={'FedAvg' if adam_skip_buffers else 'Adam'})"
        )
        adam_cls = FedAdamSecure if use_secagg else FedAdamSaveModelPlotLossesEarlyStopping
        strategy = adam_cls(
            **strategy_kwargs,
            **strategy_kwargs_secagg,
            eta=eta, beta_1=beta_1, beta_2=beta_2, tau=tau,
            adam_param_mask=adam_param_mask,
        )
    else:
        mu = config_float(config, "mu", 0.0)
        print(f"[INFO] Strategy: {'FedProx (mu=%g)' % mu if mu > 0 else 'FedAvg'}")
        avg_cls = FedAvgSecure if use_secagg else FedAvgSaveModelPlotLossesEarlyStopping
        strategy = avg_cls(**strategy_kwargs, **strategy_kwargs_secagg)

    # ============================================================
    # 4. Start federated training
    # ============================================================

    try:
        strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            train_config=ConfigRecord({"num_local_epochs": num_local_epochs}),
            num_rounds=num_rounds,
            evaluate_fn=None,
        )
    # Raised by the strategy when the early stopping criteria are met
    except EarlyStopException:
        print("[EARLY STOP] Flower run stopped early.")
