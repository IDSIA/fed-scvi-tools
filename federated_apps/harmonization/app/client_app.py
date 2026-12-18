"""FedHarmonize: Flower client app for federated gene-set harmonization."""

from logging import DEBUG, INFO

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.common.logger import log

from app.task_harmonize import (
    preprocessing_harmonize_client_evaluate,
    preprocessing_harmonize_client_train,
)
from app.utils import resolve_client_config

app = ClientApp()


# ============================================================
# Training endpoint
# ============================================================


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Send the local gene list and categorical metadata to the server."""
    config, partition_id = resolve_client_config(context)

    log(INFO, "[partition=%s] Harmonize train started", partition_id)

    arrays = preprocessing_harmonize_client_train(config=config, partition_id=partition_id)

    log(
        INFO,
        "[partition=%s] Harmonize train complete — sending %d array(s)",
        partition_id, len(arrays),
    )

    content = RecordDict({
        "arrays": ArrayRecord(numpy_ndarrays=arrays),
        "metrics": MetricRecord({"client-weight": 1}),
    })
    return Message(content=content, reply_to=msg)


# ============================================================
# Evaluation endpoint
# ============================================================


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Receive the harmonized gene list + metadata and reindex the local AnnData."""
    config, partition_id = resolve_client_config(context)

    log(INFO, "[partition=%s] Harmonize evaluate started", partition_id)

    ndarrays = msg.content["arrays"].to_numpy_ndarrays()
    received_genes = ndarrays[0]    # array[0]: harmonized gene list
    received_metadata = ndarrays[1] # array[1]: global metadata dict

    log(
        DEBUG,
        "[partition=%s] Received broadcast — genes=%d bytes, metadata=%d bytes",
        partition_id, len(received_genes), len(received_metadata),
    )

    preprocessing_harmonize_client_evaluate(
        config=config,
        received_genes=received_genes,
        received_metadata=received_metadata,
    )

    log(INFO, "[partition=%s] Harmonize evaluate complete", partition_id)

    content = RecordDict({"metrics": MetricRecord({"client-weight": 1})})
    return Message(content=content, reply_to=msg)
