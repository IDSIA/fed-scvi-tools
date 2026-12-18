"""FedPreprocessing: Flower client app for federated preprocessing."""

from logging import DEBUG, INFO

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.common.logger import log

from app.registry import get_step
from app.utils import resolve_client_config

app = ClientApp()

# Local steps still reply with an array, so that both kinds of step go through
# the same round structure; its content is never read.
_DUMMY_ARRAY = [np.zeros(1, dtype=np.float64)]


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Compute the local statistics the server needs (or run a local-only step)."""
    config, partition_id = resolve_client_config(context)
    preprocessing_type = config["preprocessing_type"]
    step = get_step(preprocessing_type)

    log(INFO, "[partition=%s] Train round started — type=%r", partition_id, preprocessing_type)

    if step.is_local:
        log(DEBUG, "[partition=%s] Running local-only fn for %r (dummy array will be sent)",
            partition_id, preprocessing_type)
        step.local(config=config)
        arrays = _DUMMY_ARRAY
    else:
        log(DEBUG, "[partition=%s] Running federated train fn for %r",
            partition_id, preprocessing_type)
        arrays = step.train(config=config)

    log(INFO, "[partition=%s] Train round complete — sending %d array(s)", partition_id, len(arrays))

    content = RecordDict({
        "arrays": ArrayRecord(numpy_ndarrays=arrays),
        "metrics": MetricRecord({"client-weight": 1}),
    })
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Apply the server's aggregated result to the local data."""
    config, partition_id = resolve_client_config(context)
    preprocessing_type = config["preprocessing_type"]
    step = get_step(preprocessing_type)

    log(INFO, "[partition=%s] Evaluate round started — type=%r", partition_id, preprocessing_type)

    received = msg.content["arrays"].to_numpy_ndarrays()[0]
    log(DEBUG, "[partition=%s] Received aggregated array — shape=%s", partition_id, received.shape)

    if step.evaluate is not None:
        step.evaluate(config=config, received=received)
    else:
        log(DEBUG, "[partition=%s] Local-only step %r — nothing to apply",
            partition_id, preprocessing_type)

    log(INFO, "[partition=%s] Evaluate round complete", partition_id)

    content = RecordDict({"metrics": MetricRecord({"client-weight": 1})})
    return Message(content=content, reply_to=msg)
