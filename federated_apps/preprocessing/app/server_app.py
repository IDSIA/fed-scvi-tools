"""FedPreprocessing: Flower server app for federated preprocessing."""

from logging import INFO

import numpy as np
from flwr.app import ArrayRecord, Context
from flwr.common.logger import log
from flwr.serverapp import Grid, ServerApp

from app.custom_strategy import FedAvgPreprocessing
from app.registry import get_step

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """
    Main entry point of the ServerApp.
    The server coordinates the federated preprocessing workflow:
      1. Create dummy initial arrays
      2. Instantiate the custom aggregation strategy
      3. Start the federated run

    One step per run: `preprocessing_type` selects it from app/registry.py.
    """
    run_config = context.run_config
    preprocessing_type = run_config["preprocessing_type"]
    get_step(preprocessing_type)  # fail fast on a typo, before any client runs

    log(INFO, "[server] Starting federated preprocessing — type=%r", preprocessing_type)

    # Flower requires initial arrays even when no model is trained
    initial_arrays = ArrayRecord(numpy_ndarrays=[np.ones((1, 1))])

    strategy = FedAvgPreprocessing(
        config=run_config,
        fraction_train=1.0,
        fraction_evaluate=1.0,
        weighted_by_key="client-weight",
    )

    # Preprocessing is stateless and completes in a single round
    strategy.start(grid=grid, initial_arrays=initial_arrays, num_rounds=1)

    log(INFO, "[server] Federated preprocessing complete")