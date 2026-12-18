"""Strategy that turns FedAvg into a one-round preprocessing aggregation."""

from __future__ import annotations

from logging import DEBUG, INFO
from typing import Any, Iterable

import numpy as np
from flwr.app import ArrayRecord, Message, MetricRecord
from flwr.common.logger import log
from flwr.serverapp.strategy import FedAvg

from app.registry import get_step


class FedAvgPreprocessing(FedAvg):
    """FedAvg whose aggregated arrays are replaced by the step's own result.

    Every client reports ``client-weight = 1``, so FedAvg's weighted mean is the
    plain arithmetic mean of the per-client statistics; the task functions
    multiply by the number of clients to recover exact federation-wide sums
    (``utils.recover_sums``).
    """

    def __init__(self, config: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.config = dict(config)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Aggregate client statistics and replace them with the final result array."""
        replies = list(replies)
        preprocessing_type = self.config["preprocessing_type"]
        step = get_step(preprocessing_type)

        log(INFO, "[server] Aggregating round %d — type=%r, clients=%d",
            server_round, preprocessing_type, len(replies))

        arrays, metrics = super().aggregate_train(server_round=server_round, replies=replies)

        if arrays is None:
            log(DEBUG, "[server] No arrays to aggregate — returning early")
            return None, metrics

        if step.is_local:
            log(DEBUG, "[server] Local-only step %r — passing dummy array through",
                preprocessing_type)
            res_arrays = np.zeros(1, dtype=np.float64)
        else:
            log(DEBUG, "[server] Running federated aggregate fn for %r", preprocessing_type)
            res_arrays = step.aggregate(
                config=self.config,
                arrays=arrays.to_numpy_ndarrays(),
                num_clients=len(replies),
            )

        log(INFO, "[server] Aggregation complete for round %d", server_round)

        return ArrayRecord(numpy_ndarrays=[res_arrays]), metrics
