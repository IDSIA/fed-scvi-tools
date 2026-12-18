"""SecAgg+ on the Message API — the client half.

Flower ships `secaggplus_mod`, but it speaks the record layout of the
pre-Message API (`fitres.parameters`, `fitres.num_examples`, ...), because the
workflow it was written for converts FitIns/FitRes on the app's behalf. Our
ClientApp speaks the Message API directly (`content["arrays"]`,
`content["metrics"]`), so the two do not fit together.

This mod runs the same protocol with the same cryptography — the four stage
functions are imported from Flower, not reimplemented — and translates between
the two layouts around the single stage that touches the model.

Nothing here is a cryptographic change. If Flower's private stage functions ever
change shape, this breaks loudly at import rather than silently producing a
wrong aggregate; `tests/test_secagg.py` is what checks the result itself.
"""

from __future__ import annotations

from typing import cast

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.client.mod.secure_aggregation.secaggplus_mod import (  # noqa: PLC2701
    SecAggPlusState,
    _collect_masked_vectors,
    _setup,
    _share_keys,
    _unmask,
    check_configs,
    check_stage,
)
from flwr.common import ndarrays_to_parameters
from flwr.common.constant import MessageType
from flwr.common.secure_aggregation.secaggplus_constants import (
    RECORD_KEY_CONFIGS,
    RECORD_KEY_STATE,
    Key,
    Stage,
)
from flwr.common.typing import Code, Status

# Record names the pre-Message API uses on the wire, which the workflow builds
# and parses. Everything in this module exists to bridge them to ours.
_IN_PARAMS = "fitins.parameters"
_IN_CONFIG = "fitins.config"
_OUT_PARAMS = "fitres.parameters"
_OUT_NUM_EXAMPLES = "fitres.num_examples"
_OUT_METRICS = "fitres.metrics"
_OUT_STATUS = "fitres.status"

#: what our ClientApp reads from the message it is given
APP_ARRAYS = "arrays"
APP_CONFIG = "config"
#: what our ClientApp puts in its reply
APP_METRICS = "metrics"
#: the weight each client's update carries into the average
NUM_EXAMPLES = "num-examples"


def _incoming_to_app_layout(content: RecordDict) -> None:
    """Rewrite the wire content into what our train handler expects, in place."""
    content[APP_ARRAYS] = content.array_records[_IN_PARAMS]
    content[APP_CONFIG] = content.config_records[_IN_CONFIG]


def _reply_to_wire_layout(content: RecordDict) -> RecordDict:
    """Rewrite our handler's reply into what the workflow parses.

    The arrays are emptied on purpose: the real values leave the client only
    inside the masked vector, which is what the protocol is for.
    """
    metrics = content.metric_records.get(APP_METRICS, MetricRecord({}))
    num_examples = int(cast(float, metrics.get(NUM_EXAMPLES, 0)))

    out = RecordDict()
    out.array_records[_OUT_PARAMS] = ArrayRecord()
    out.metric_records[_OUT_NUM_EXAMPLES] = MetricRecord({"num_examples": num_examples})
    out.config_records[_OUT_METRICS] = ConfigRecord(
        {k: v for k, v in metrics.items() if k != NUM_EXAMPLES}
    )
    out.config_records[_OUT_STATUS] = ConfigRecord(
        {"code": int(Code.OK.value), "message": str(Status(Code.OK, "").message)}
    )
    return out


def secagg_mod(msg: Message, ctxt, call_next) -> Message:
    """Run the SecAgg+ protocol around a Message-API train handler.

    Transparent when the run is not using the protocol: a message without the
    protocol's config record is passed straight through. Flower's own mod is not
    — it raises on the missing record — which means it can only be installed in
    an app that always uses secure aggregation. This one can be installed once
    and switched on from the run config.
    """
    if msg.metadata.message_type != MessageType.TRAIN:
        return call_next(msg, ctxt)
    if RECORD_KEY_CONFIGS not in msg.content.config_records:
        return call_next(msg, ctxt)

    if RECORD_KEY_STATE not in ctxt.state.config_records:
        ctxt.state.config_records[RECORD_KEY_STATE] = ConfigRecord({})
    state = SecAggPlusState(**ctxt.state.config_records[RECORD_KEY_STATE])

    configs = msg.content.config_records[RECORD_KEY_CONFIGS]
    check_stage(state.current_stage, configs)
    state.current_stage = cast(str, configs.pop(Key.STAGE))
    check_configs(state.current_stage, configs)

    out_content = RecordDict()
    if state.current_stage == Stage.SETUP:
        state.nid = msg.metadata.dst_node_id
        res = _setup(state, configs)
    elif state.current_stage == Stage.SHARE_KEYS:
        res = _share_keys(state, configs)
    elif state.current_stage == Stage.COLLECT_MASKED_VECTORS:
        # The only stage that runs the model: hand our handler the layout it
        # knows, then mask what it produced.
        _incoming_to_app_layout(msg.content)
        reply = call_next(msg, ctxt)

        arrays = reply.content.array_records[APP_ARRAYS]
        metrics = reply.content.metric_records[APP_METRICS]
        num_examples = int(cast(float, metrics[NUM_EXAMPLES]))
        res = _collect_masked_vectors(
            state,
            configs,
            num_examples,
            ndarrays_to_parameters(arrays.to_numpy_ndarrays()),
        )
        out_content = _reply_to_wire_layout(reply.content)
    elif state.current_stage == Stage.UNMASK:
        res = _unmask(state, configs)
    else:
        raise ValueError(f"Unknown SecAgg+ stage: {state.current_stage}")

    ctxt.state.config_records[RECORD_KEY_STATE] = ConfigRecord(state.to_dict())
    out_content.config_records[RECORD_KEY_CONFIGS] = ConfigRecord(res, False)
    return Message(out_content, reply_to=msg)
