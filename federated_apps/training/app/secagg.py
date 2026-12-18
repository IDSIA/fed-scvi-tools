"""SecAgg+ on the Message API — the server half.

Flower's `SecAggPlusWorkflow` implements the protocol, but it drives a strategy
from the pre-Message API: it asks `configure_fit` for per-client instructions and
hands `aggregate_fit` the unmasked result. Our strategies speak Messages and are
driven by `Strategy.start()`, which takes no workflow.

Rather than fork the protocol, this module reuses it unchanged and adapts what
surrounds it: a shim that presents a Message-API strategy through the older
interface, plus the bookkeeping `SecAggPlusWorkflow` expects to find in a
`LegacyContext`. The cryptography is Flower's, untouched.

What the protocol gives back, and why aggregation is not done twice: the unmask
stage already produces the weighted average of the client updates. Flower's
workflow then hands that same vector to every client's result before calling
`aggregate_fit`, so the strategy's own weighted mean is an identity on the arrays
while its metric aggregation, diagnostics and bookkeeping still run. This shim
keeps that behaviour: `aggregate_train` sees one reply per client, each carrying
the aggregate and that client's own metrics.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import Context, Parameters
from flwr.common import recorddict_compat as compat
from flwr.common.constant import MessageType
from flwr.server import ClientManager, Grid, LegacyContext, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.compat.app_utils import start_update_client_manager_thread
from flwr.server.strategy import Strategy as LegacyStrategy
from flwr.server.workflow import SecAggPlusWorkflow
from flwr.server.workflow.constant import MAIN_CONFIGS_RECORD, MAIN_PARAMS_RECORD, Key

from app.secagg_mod import APP_METRICS, NUM_EXAMPLES

# The wire layout the workflow parses out of the client replies
_OUT_METRICS = "fitres.metrics"


class MessageApiStrategyShim(LegacyStrategy):
    """Presents a Message-API strategy through the interface the workflow drives.

    It takes no decisions of its own: sampling is "everyone available", which is
    what our runs do (fraction_train = 1.0), and the aggregation is delegated.
    """

    def __init__(
        self,
        aggregate_fn: Callable[[int, list[Message]], tuple[Any, Any]],
        train_config: ConfigRecord | dict[str, Any] | None = None,
    ) -> None:
        # A callable rather than the strategy itself: the strategy that turns
        # SecAgg+ on is the same one that aggregates, so passing it here would
        # send the round straight back into the protocol.
        self.aggregate_fn = aggregate_fn
        self.train_config = dict(train_config or {})
        self.last_metrics: Optional[MetricRecord] = None

    # -- the workflow calls these --------------------------------------------

    def initialize_parameters(self, client_manager: ClientManager) -> Optional[Parameters]:
        return None  # the arrays are put in the context before each round

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> list[tuple[ClientProxy, Any]]:
        from flwr.common import FitIns

        available = client_manager.num_available()
        clients = client_manager.sample(num_clients=available, min_num_clients=available)
        config = {**self.train_config, "server-round": server_round}
        return [(client, FitIns(parameters, config)) for client in clients]

    def aggregate_fit(
        self, server_round: int, results: list[tuple[ClientProxy, Any]], failures: list[Any]
    ) -> tuple[Optional[Parameters], dict[str, Any]]:
        """Hand the unmasked aggregate to the wrapped strategy, as Messages."""
        replies = [
            _as_message(fitres, aggregated=fitres.parameters, node_id=client.node_id)
            for client, fitres in results
        ]
        arrays, metrics = self.aggregate_fn(server_round, replies)
        self.last_metrics = metrics
        if arrays is None:
            return None, {}
        return compat.arrayrecord_to_parameters(arrays, keep_input=True), {}

    # -- evaluation stays on the Message API, so these are never used ---------

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


def _as_message(fitres: Any, aggregated: Parameters, node_id: int) -> Message:
    """Rebuild one client's reply in the layout `aggregate_train` reads.

    The arrays are the aggregate — the same for every client, as the protocol
    produced it — while the metrics are that client's own, so per-client
    diagnostics keep working.
    """
    metrics = dict(fitres.metrics or {})
    metrics[NUM_EXAMPLES] = int(fitres.num_examples)
    content = RecordDict(
        {
            "arrays": compat.parameters_to_arrayrecord(aggregated, keep_input=True),
            APP_METRICS: MetricRecord(
                {k: v for k, v in metrics.items() if isinstance(v, (int, float, bool))}
            ),
        }
    )
    return Message(content=content, dst_node_id=node_id, message_type=MessageType.TRAIN)


class SecAggPlusRounds:
    """Runs training rounds of a Message-API strategy through SecAgg+.

    Usage: build one, then call `train_round` in place of
    `grid.send_and_receive(strategy.configure_train(...))` followed by
    `strategy.aggregate_train(...)`.
    """

    def __init__(
        self,
        aggregate_fn: Callable[[int, list[Message]], tuple[Any, Any]],
        context: Context,
        num_rounds: int,
        num_shares: int | float,
        reconstruction_threshold: int | float,
        train_config: ConfigRecord | dict[str, Any] | None = None,
        **workflow_kwargs: Any,
    ) -> None:
        self.shim = MessageApiStrategyShim(aggregate_fn, train_config)
        self.legacy_context = LegacyContext(
            context=context,
            config=ServerConfig(num_rounds=num_rounds),
            strategy=self.shim,
        )
        self.legacy_context.state.config_records[MAIN_CONFIGS_RECORD] = ConfigRecord()
        self.workflow = SecAggPlusWorkflow(
            num_shares=num_shares,
            reconstruction_threshold=reconstruction_threshold,
            **workflow_kwargs,
        )
        self._node_thread: Any = None
        self._stop: Any = None

    def __enter__(self) -> "SecAggPlusRounds":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def connect(self, grid: Grid) -> None:
        """Register the nodes with the client manager the workflow samples from."""
        self._node_thread, self._stop, done = start_update_client_manager_thread(
            grid, self.legacy_context.client_manager
        )
        done.wait()

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
            self._node_thread.join()
            self._stop = None

    def train_round(
        self, grid: Grid, server_round: int, arrays: ArrayRecord
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """One training round, aggregated under SecAgg+."""
        state = self.legacy_context.state
        state.config_records[MAIN_CONFIGS_RECORD][Key.CURRENT_ROUND] = server_round
        state.array_records[MAIN_PARAMS_RECORD] = arrays

        self.workflow(grid, self.legacy_context)

        return state.array_records.get(MAIN_PARAMS_RECORD), self.shim.last_metrics


class SecureAggregationMixin:
    """Runs the training half of every round under SecAgg+.

    `Strategy.start()` is a plain loop — configure_train, send, aggregate_train —
    with no seam where a four-stage protocol could be inserted, so this mirrors
    that loop and replaces the training step. Evaluation stays on the Message
    API: it sends back metrics, not model updates, so there is nothing to mask.

    Mix it in *before* the strategy so that `start` resolves here:

        class FedAvgSecure(SecureAggregationMixin, FedAvgSaveModelPlotLosses): ...

    With `secagg=None` it does nothing and defers to the strategy underneath, so
    a run that does not ask for secure aggregation behaves exactly as before.
    """

    def __init__(
        self,
        *,
        secagg: Optional[dict[str, Any]] = None,
        context: Optional[Context] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # e.g. {"num_shares": 3, "reconstruction_threshold": 2}
        self.secagg_settings = secagg
        # the protocol needs the run Context, which only the ServerApp has
        self.secagg_context = context
        if secagg and context is None:
            raise ValueError("secure aggregation needs the run Context; pass context=...")

    def start(  # noqa: PLR0913
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[Callable[[int, ArrayRecord], Optional[MetricRecord]]] = None,
    ) -> Any:
        if not self.secagg_settings:
            return super().start(  # type: ignore[misc]
                grid=grid,
                initial_arrays=initial_arrays,
                num_rounds=num_rounds,
                timeout=timeout,
                train_config=train_config,
                evaluate_config=evaluate_config,
                evaluate_fn=evaluate_fn,
            )

        from logging import INFO

        from flwr.common import log
        from flwr.serverapp.strategy.result import Result

        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()

        log(INFO, "Starting %s under SecAgg+ (%s)", type(self).__name__, self.secagg_settings)
        self.summary()  # type: ignore[attr-defined]

        rounds = SecAggPlusRounds(
            # the aggregation of the strategy underneath, so the round does not
            # come back through the protocol
            aggregate_fn=super().aggregate_train,  # type: ignore[misc]
            context=self.secagg_context,
            num_rounds=num_rounds,
            train_config=train_config,
            **self.secagg_settings,
        )

        arrays = initial_arrays
        if evaluate_fn:
            res = evaluate_fn(0, arrays)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res

        try:
            rounds.connect(grid)
            for current_round in range(1, num_rounds + 1):
                log(INFO, "")
                log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

                agg_arrays, agg_metrics = rounds.train_round(grid, current_round, arrays)
                if agg_arrays is not None:
                    result.arrays = agg_arrays
                    arrays = agg_arrays
                if agg_metrics is not None:
                    result.train_metrics_clientapp[current_round] = agg_metrics

                evaluate_replies = grid.send_and_receive(
                    messages=self.configure_evaluate(  # type: ignore[attr-defined]
                        current_round, arrays, evaluate_config, grid
                    ),
                    timeout=timeout,
                )
                agg_evaluate_metrics = self.aggregate_evaluate(  # type: ignore[attr-defined]
                    current_round, evaluate_replies
                )
                if agg_evaluate_metrics is not None:
                    result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

                if evaluate_fn:
                    res = evaluate_fn(current_round, arrays)
                    if res is not None:
                        result.evaluate_metrics_serverapp[current_round] = res
        finally:
            rounds.stop()

        # The model is saved by the strategy inside aggregate_train when the
        # last round is reached, exactly as on the ordinary path.
        return result
