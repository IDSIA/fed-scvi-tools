"""Tests for the federated training app (federated_apps/training).

Run with:  python tests/test_training_app.py     (no pytest needed)

These build real scvi-tools models on tiny synthetic data — no training — to
check the contract every architecture has to satisfy: the server and the
clients must produce models whose weights line up, the categorical covariates
must be pinned to the federation-wide lists, and an architecture whose task
module is missing must disable itself instead of breaking the app.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_loader import ROOT, TRAINING, import_app_module  # noqa: E402

GENES = [f"gene{i:03d}" for i in range(40)]
BATCHES = ["tech0", "tech1", "tech2"]
CELL_TYPES = ["alpha", "beta"]
N_PROTEINS = 6
N_RNA, N_ATAC = 25, 15          # MultiVI: RNA features first, ATAC regions after
ALL_MODELS = ("scvi", "scanvi", "totalvi", "multivi")


def meta_for(model_type: str) -> dict:
    meta = {"genes": GENES, "batch_labels": BATCHES, "cell_types": list(CELL_TYPES)}
    if model_type == "totalvi":
        meta["n_proteins"] = N_PROTEINS
    if model_type == "multivi":
        meta.update({"n_rna_genes": N_RNA, "n_atac_regions": N_ATAC})
    return meta


def client_adata(model_type: str, batch_key: str, n_obs: int = 30) -> anndata.AnnData:
    rng = np.random.default_rng(0)
    adata = anndata.AnnData(
        X=rng.poisson(2.0, size=(n_obs, len(GENES))).astype(np.float32),
        obs=pd.DataFrame(
            {
                batch_key: [BATCHES[i % len(BATCHES)] for i in range(n_obs)],
                "celltype": [CELL_TYPES[i % len(CELL_TYPES)] for i in range(n_obs)],
            },
            index=[f"cell{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=GENES),
    )
    adata.layers["counts"] = adata.X.copy()
    if model_type == "totalvi":
        adata.obsm["protein_counts"] = rng.poisson(5.0, size=(n_obs, N_PROTEINS)).astype(np.float32)
    if model_type == "multivi":
        adata.var["feature_types"] = ["GEX"] * N_RNA + ["ATAC"] * N_ATAC
    return adata


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_registry_lists_the_architectures():
    registry = import_app_module(TRAINING, "registry")
    assert set(registry.ARCHITECTURES) == set(ALL_MODELS), registry.ARCHITECTURES
    for name, arch in registry.ARCHITECTURES.items():
        assert arch.name == name
        assert "genes" in arch.required_metadata and "batch_labels" in arch.required_metadata
    try:
        registry.get_architecture("peakvi")
    except ValueError as err:
        assert "Unknown model_type" in str(err) and "scvi" in str(err)
    else:
        raise AssertionError("get_architecture should reject an unknown model_type")


def test_a_missing_task_module_only_disables_its_architecture():
    """task_totalvi.py is not shipped to every collaborator (it is gitignored)."""
    tmp = Path(tempfile.mkdtemp(prefix="fedtrain_"))
    try:
        shutil.copytree(TRAINING / "app", tmp / "app")
        (tmp / "app" / "task_totalvi.py").unlink()
        shutil.rmtree(tmp / "app" / "__pycache__", ignore_errors=True)
        code = (
            "import sys; sys.path.insert(0, '.');"
            "import app.client_app, app.server_app;"
            "from app.registry import ARCHITECTURES, get_architecture;"
            "print(sorted(ARCHITECTURES));"
            "get_architecture('totalvi')"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=tmp,
                             capture_output=True, text=True)
        available = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert "'totalvi'" not in available, available
        assert "'scvi'" in available and "'scanvi'" in available, available + out.stderr
        assert "Unknown model_type: 'totalvi'" in out.stderr, out.stderr[-800:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_server_and_client_models_have_matching_weights():
    """The server builds its model on a dummy AnnData, the clients on real data:
    the two must produce state dicts Flower can exchange array by array."""
    registry = import_app_module(TRAINING, "registry")
    task_utils = import_app_module(TRAINING, "task_utils")

    for model_type in ALL_MODELS:
        arch = registry.get_architecture(model_type)
        meta = meta_for(model_type)
        config = {}
        batch_key = arch.setup_kwargs(meta, config)["batch_key"]

        server_model = arch.create(arch.dummy_adata(meta, config), meta, config, seed=42)
        client_model = arch.create(client_adata(model_type, batch_key), meta, config, seed=42)

        server_w = task_utils.get_weights(server_model)
        client_w = task_utils.get_weights(client_model)
        assert len(server_w) == len(client_w), model_type
        assert [w.shape for w in server_w] == [w.shape for w in client_w], model_type

        # the same seed must give the same initial weights on both sides
        assert all(np.allclose(a, b) for a, b in zip(server_w, client_w)), \
            f"{model_type}: server and client initial weights differ"

        # round-trip through Flower's array list
        noise = [w + 1.0 for w in server_w]
        task_utils.set_weights(client_model, noise)
        assert all(np.allclose(a, b) for a, b in zip(task_utils.get_weights(client_model), noise)), \
            model_type


def test_batch_categories_come_from_the_metadata():
    """A client that holds only some batches must still encode all of them."""
    registry = import_app_module(TRAINING, "registry")
    arch = registry.get_architecture("scvi")
    meta = meta_for("scvi")

    adata = client_adata("scvi", "tech")
    adata = adata[adata.obs["tech"] == "tech0"].copy()      # one batch only
    model = arch.create(adata, meta, {}, seed=42)
    assert model.adata.obs["tech"].cat.categories.tolist() == BATCHES

    # a value the federation does not know about is an error, not a silent NaN
    adata.obs["tech"] = "tech_unknown"
    try:
        arch.create(adata, meta, {}, seed=42)
    except ValueError as err:
        assert "not in metadata.json" in str(err)
    else:
        raise AssertionError("an unknown batch label should be rejected")


def test_obs_keys_are_configurable():
    """A dataset with different column names only needs run-config overrides."""
    registry = import_app_module(TRAINING, "registry")
    arch = registry.get_architecture("scvi")
    meta = meta_for("scvi")
    config = {"batch_key": "site", "counts_layer": "raw"}

    adata = client_adata("scvi", "site")
    adata.layers["raw"] = adata.layers.pop("counts")
    model = arch.create(adata, meta, config, seed=42)
    assert model.adata_manager.data_registry["batch"]["attr_key"] == "_scvi_batch"
    assert "site" in model.adata.obs.columns


def test_missing_metadata_is_reported_clearly():
    registry = import_app_module(TRAINING, "registry")
    for model_type, missing_key in (("scanvi", "cell_types"), ("totalvi", "n_proteins"),
                                    ("multivi", "n_atac_regions")):
        arch = registry.get_architecture(model_type)
        meta = {k: v for k, v in meta_for(model_type).items() if k != missing_key}
        try:
            arch.check_metadata(meta, "metadata.json")
        except ValueError as err:
            assert missing_key in str(err), str(err)
        else:
            raise AssertionError(f"{model_type} should require {missing_key}")


def test_train_kwargs_per_architecture():
    """The KL weight has to reach the training plan on every architecture, and
    TOTALVI needs its own handling because train() overwrites those plan keys."""
    registry = import_app_module(TRAINING, "registry")
    task_utils = import_app_module(TRAINING, "task_utils")

    # legacy behaviour: scvi-tools' own (restarting) warmup
    assert task_utils.kl_weight_for_round(-1, 5) is None
    assert task_utils.kl_weight_for_round(0, 1) == 1.0
    assert task_utils.kl_weight_for_round(40, 21) == 0.5
    assert task_utils.kl_weight_for_round(40, 100) == 1.0

    scvi_kwargs = registry.get_architecture("scvi").train_kwargs(kl_weight=0.5, client_lr=1e-3)
    assert scvi_kwargs["train_size"] == 1.0
    assert scvi_kwargs["plan_kwargs"]["max_kl_weight"] == 0.5
    assert scvi_kwargs["plan_kwargs"]["lr"] == 1e-3
    assert scvi_kwargs["plan_kwargs"]["n_epochs_kl_warmup"] == 0

    totalvi_kwargs = registry.get_architecture("totalvi").train_kwargs(kl_weight=0.5, client_lr=1e-3)
    assert totalvi_kwargs["train_size"] == 0.9
    assert totalvi_kwargs["n_epochs_kl_warmup"] == 0, "TOTALVI takes it as a train() argument"
    assert totalvi_kwargs["lr"] == 1e-3
    assert totalvi_kwargs["plan_kwargs"] == {"max_kl_weight": 0.5, "min_kl_weight": 0.0}

    # no schedule requested: nothing is forced on the plan
    assert "plan_kwargs" not in registry.get_architecture("scvi").train_kwargs(
        kl_weight=None, client_lr=0.0)


# The run-config keys the training scripts pass are checked against the app's
# declared keys in tests/test_scripts_config.py, which goes through the shared
# driver and so covers every dataset.


def declared_config_keys() -> set[str]:
    import tomllib

    return set(tomllib.loads(
        (TRAINING / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"])


def test_multivi_feature_layout():
    """MultiVI slices X by position, so a wrong RNA/ATAC order is a silent disaster."""
    registry = import_app_module(TRAINING, "registry")
    arch = registry.get_architecture("multivi")
    meta = meta_for("multivi")

    assert arch.feature_split(meta) == (N_RNA, N_ATAC)

    # the split has to describe the same var axis as the gene list
    try:
        arch.feature_split({**meta, "n_atac_regions": N_ATAC + 1})
    except ValueError as err:
        assert "same var axis" in str(err)
    else:
        raise AssertionError("an inconsistent feature split should be rejected")

    # ATAC regions placed before the genes must be caught
    adata = client_adata("multivi", "batch")
    adata.var["feature_types"] = ["ATAC"] * N_ATAC + ["GEX"] * N_RNA
    try:
        arch.create(adata, meta, {}, seed=42)
    except ValueError as err:
        assert "RNA features first" in str(err)
    else:
        raise AssertionError("a wrong feature order should be rejected")

    # mosaic runs add the modality as a covariate, with a fixed category list
    setup = arch.setup_kwargs(meta, {"modality_key": "modality"})
    assert setup["categorical_covariate_keys"] == ["modality"]
    assert "categorical_covariate_keys" not in arch.setup_kwargs(meta, {})

    # MULTIVI.train overwrites plan_kwargs exactly like TOTALVI's
    kwargs = arch.train_kwargs(kl_weight=0.5, client_lr=1e-3)
    assert kwargs["train_size"] == 0.9
    assert kwargs["save_best"] is False, \
        "SaveBestState would roll the client back to its best local epoch"
    assert kwargs["n_epochs_kl_warmup"] == 0 and kwargs["lr"] == 1e-3
    assert kwargs["plan_kwargs"] == {"max_kl_weight": 0.5, "min_kl_weight": 0.0}


def test_removed_config_keys_are_gone_from_the_scripts():
    """Keys the app no longer declares must not be passed by any entry point.

    `use_secagg` / `num_shares` / `reconstruction_threshold` used to be here too,
    from when the SecAgg+ wiring was dead code and the keys were removed with it.
    They are declared again since the protocol actually works, so they belong in
    the live set below, not here.
    """
    removed = {"num_clients", "input_model_path", "fraction_evaluate"}
    declared = declared_config_keys()
    assert not (removed & declared), removed & declared
    for key in ("use_secagg", "num_shares", "reconstruction_threshold"):
        assert key in declared, f"{key} backs a working feature and must stay declared"
    for script in sorted((ROOT / "scripts").rglob("*.py")):
        src = script.read_text()
        for key in sorted(removed):
            assert f'"{key}"' not in src, f"{script.relative_to(ROOT)} still passes {key}"


if __name__ == "__main__":
    import traceback

    failures = 0
    for name, fn in sorted(dict(globals()).items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failures += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{'ALL TESTS PASSED' if not failures else f'{failures} TEST(S) FAILED'}")
    sys.exit(1 if failures else 0)
