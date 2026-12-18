"""Custom Flower strategy for gene-set harmonization.

Unlike the preprocessing app, here clients send *byte-encoded gene lists and
categorical metadata* rather than numeric statistics.  FedAvg's arithmetic mean
is meaningless for byte data, so this strategy collects raw per-client arrays
and passes them directly to the aggregate function.
"""

from __future__ import annotations

from logging import DEBUG, INFO
from typing import Any, Iterable

import numpy as np
from flwr.app import ArrayRecord, Message, MetricRecord
from flwr.common.logger import log
from flwr.serverapp.strategy import FedAvg

from app.task_harmonize import preprocessing_harmonize_server_aggregate


class HarmonizationStrategy(FedAvg):
    """FedAvg subclass that collects raw per-client arrays for gene-list aggregation.

    Each client sends two arrays:
      - ``array[0]``: uint8-encoded JSON gene list.
      - ``array[1]``: uint8-encoded JSON categorical metadata dict.

    ``aggregate_train`` extracts both from every reply *before* FedAvg can
    average them (which would corrupt byte payloads), then calls the domain
    aggregate function and returns two broadcast arrays in the same positions.
    """

    def __init__(self, config: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.config = dict(config)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Aggregate client gene lists + metadata; return harmonized broadcast arrays."""
        replies = list(replies)
        num_clients = len(replies)

        log(
            INFO,
            "[server] harmonize — aggregating round %d, clients=%d",
            server_round, num_clients,
        )

        client_gene_arrays: list[np.ndarray] = []
        client_meta_arrays: list[np.ndarray] = []

        total_weight = 0.0
        weighted_metric_sum: dict[str, float] = {}

        for msg in replies:
            ndarrays = msg.content["arrays"].to_numpy_ndarrays()
            gene_arr = ndarrays[0].astype(np.uint8)
            meta_arr = ndarrays[1].astype(np.uint8)
            client_gene_arrays.append(gene_arr)
            client_meta_arrays.append(meta_arr)
            log(
                DEBUG,
                "[server] received from client — genes=%d bytes, meta=%d bytes",
                len(gene_arr), len(meta_arr),
            )

            # Aggregate metrics manually — we cannot call super().aggregate_train()
            # because FedAvg tries to average the uint8 payload arrays, which have
            # different lengths across clients and would raise a broadcast error.
            client_metrics = msg.content.get("metrics")
            weight = float(
                client_metrics["client-weight"]
                if client_metrics is not None and "client-weight" in client_metrics
                else 1.0
            )
            total_weight += weight
            if client_metrics is not None:
                for k, v in client_metrics.items():
                    weighted_metric_sum[k] = weighted_metric_sum.get(k, 0.0) + float(v) * weight

        agg_metrics = (
            MetricRecord({k: v / total_weight for k, v in weighted_metric_sum.items()})
            if weighted_metric_sum
            else None
        )

        harmonized_array, metadata_array = preprocessing_harmonize_server_aggregate(
            config=self.config,
            client_gene_arrays=client_gene_arrays,
            client_meta_arrays=client_meta_arrays,
            num_clients=num_clients,
        )

        log(INFO, "[server] harmonize — aggregation complete for round %d", server_round)

        # Broadcast both arrays: clients unpack them in the same order.
        return ArrayRecord(numpy_ndarrays=[harmonized_array, metadata_array]), agg_metrics