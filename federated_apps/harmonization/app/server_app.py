"""FedHarmonize: Flower server app for federated gene-set harmonization."""

from logging import INFO
from pathlib import Path

import numpy as np
from flwr.app import ArrayRecord, Context
from flwr.common.logger import log
from flwr.serverapp import Grid, ServerApp

from app.custom_strategy import HarmonizationStrategy

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """
    Main entry point of the ServerApp.

    Coordinates the federated harmonization workflow:
      1. Clients send their local gene lists (round 1 — train).
      2. Server computes the harmonized gene set and broadcasts it.
      3. Clients reindex their local AnnData and write the output (round 1 — evaluate).

    The output of this app feeds directly into the preprocessing app:
      - Each client writes ``train_harmonized.h5ad`` (or the configured output file).
      - Each client writes ``metadata.json`` (genes, cell types, batch labels).
      - The server writes the same ``metadata.json`` to ``server_folder_path``.

    Set ``input_adata_file`` in the preprocessing app's config to
    ``train_harmonized.h5ad`` (or whatever ``output_adata_file`` is set to here).
    """
    run_config = context.run_config
    strategy_name = run_config.get("harmonization_strategy", "intersection")

    log(INFO, "[server] Starting federated harmonization — strategy=%r", strategy_name)

    # Flower requires initial arrays; content is irrelevant here
    initial_arrays = ArrayRecord(numpy_ndarrays=[np.ones((1, 1))])

    # Ensure server output folder exists
    server_folder = Path(run_config["server_folder_path"])
    server_folder.mkdir(parents=True, exist_ok=True)

    strategy = HarmonizationStrategy(
        config=run_config,
        fraction_train=1.0,
        fraction_evaluate=1.0,
        weighted_by_key="client-weight",
    )

    # Harmonization completes in a single round (collect → aggregate → broadcast)
    strategy.start(grid=grid, initial_arrays=initial_arrays, num_rounds=1)

    log(INFO, "[server] Federated harmonization complete")
