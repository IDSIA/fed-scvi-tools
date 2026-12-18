"""The contract every scvi-tools architecture implements.

Adding an architecture (MultiVI, PEAKVI, ...) means:

  1. writing ``task_<name>.py`` with a subclass of :class:`Architecture` that
     fills in ``setup_kwargs``, ``create`` and ``dummy_adata``, exposed as the
     module-level name ``ARCHITECTURE``;
  2. adding that module to ``_MODULES`` in ``registry.py``;
  3. running with ``model_type='<name>'``.

Nothing else in the app knows about specific models: the ClientApp, the
ServerApp and the strategies only see the interface below.
"""

from __future__ import annotations

from typing import Any

from anndata import AnnData


class Architecture:
    """How one scvi-tools model is built, set up and trained in the federation."""

    #: value of the ``model_type`` run-config key
    name: str = ""
    #: keys this architecture needs in metadata.json (written by the preprocessing apps)
    required_metadata: tuple[str, ...] = ("genes", "batch_labels")

    # ------------------------------------------------------------------
    # To implement in each task_<name>.py
    # ------------------------------------------------------------------

    def setup_kwargs(self, meta: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        """Keyword arguments for ``Model.setup_anndata`` (batch key, layer, ...).

        Read every key from *config* with an architecture-specific default, so a
        dataset with different obs column names only needs run-config overrides.
        """
        raise NotImplementedError

    def create(
        self,
        adata: AnnData,
        meta: dict[str, Any],
        config: dict[str, Any],
        seed: int,
    ) -> Any:
        """Set up *adata* and return an untrained model.

        Flower overwrites the weights right after, so the initial values only
        have to be consistent between the server and every client — which is
        what the seed is for.
        """
        raise NotImplementedError

    def dummy_adata(self, meta: dict[str, Any], config: dict[str, Any]) -> AnnData:
        """Minimal AnnData with the federation's genes/batches, for server-side init.

        The server holds no data but still needs a model object to hold the
        global weights, so it builds one on an empty AnnData.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Provided; override only when the model needs something different
    # ------------------------------------------------------------------

    def register_valid(
        self,
        model: Any,
        adata_valid: AnnData,
        meta: dict[str, Any],
        config: dict[str, Any],
    ) -> None:
        """Register the validation AnnData with the same setup as the training one,
        so evaluation does not log a data transfer on every call."""
        type(model).setup_anndata(adata_valid, **self.setup_kwargs(meta, config))

    def train_kwargs(self, *, kl_weight: float | None, client_lr: float) -> dict[str, Any]:
        """Extra arguments for one round of local ``model.train(...)``.

        *kl_weight* is the KL weight this round should use (``None`` keeps
        scvi-tools' own schedule), *client_lr* <= 0 keeps the model's default
        learning rate.  Both go through the training plan for SCVI-style models;
        architectures whose ``train()`` overwrites those plan keys override this.

        ``train_size=1.0``: the client trains on all of its data and only the
        server evaluates, so a local validation split would just waste cells.
        """
        train_args: dict[str, Any] = {"train_size": 1.0}
        plan_kwargs: dict[str, Any] = {}
        if kl_weight is not None:
            plan_kwargs.update({
                "n_epochs_kl_warmup": 0,
                "n_steps_kl_warmup": 0,
                "max_kl_weight": kl_weight,
                "min_kl_weight": 0.0,
            })
        if client_lr > 0:
            plan_kwargs["lr"] = client_lr
        if plan_kwargs:
            train_args["plan_kwargs"] = plan_kwargs
        return train_args

    def check_metadata(self, meta: dict[str, Any], source: str) -> None:
        """Fail early, with the missing key named, instead of deep inside scvi-tools."""
        missing = [k for k in self.required_metadata if k not in meta]
        if missing:
            raise ValueError(
                f"{source} is missing {missing} required by model_type='{self.name}'; "
                "it is written by the harmonization/preprocessing apps"
            )
