"""Tests for the two federated preprocessing apps (federated_apps/harmonization, federated_apps/preprocessing).

Run with:  python tests/test_apps.py          (no pytest needed)
           pytest tests/test_apps.py          (works too)

The federated steps are exercised through their own train / aggregate / evaluate
functions, driven by the same arithmetic the Flower strategy uses: every client
reports ``client-weight = 1``, so the server sees the arithmetic mean of the
per-client arrays.  The results are compared against plain scanpy run on the
pooled data — the federated pipeline must agree with the centralised one.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_loader import HARMONIZATION, PREPROCESSING, import_app_module  # noqa: E402

SEED = 0


# ---------------------------------------------------------------------------
# Synthetic federation
# ---------------------------------------------------------------------------

N_CLIENTS = 4
N_GENES = 120
CELLS_PER_CLIENT = 60


def make_client_adata(rng: np.random.Generator, genes: list[str], batches: list[str], n_obs: int,
                      prefix: str) -> anndata.AnnData:
    counts = rng.poisson(1.5, size=(n_obs, len(genes))).astype(np.float32)
    # a few genes with a much higher variance, so HVG selection has structure
    counts[:, ::7] += rng.poisson(8.0, size=(n_obs, len(counts[0, ::7]))).astype(np.float32)
    # and a few rare ones, expressed in a single cell, for gene filtering to drop
    rare = [i for i, g in enumerate(genes) if int(g[-3:]) % 11 == 0]
    counts[:, rare] = 0.0
    counts[0, rare] = 1.0
    adata = anndata.AnnData(
        X=sp.csr_matrix(counts),
        obs=pd.DataFrame(
            {
                "tech": rng.choice(batches, size=n_obs),
                "celltype": rng.choice(["alpha", "beta", "delta"], size=n_obs),
            },
            index=[f"{prefix}_cell{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["protein"] = rng.normal(size=(n_obs, 5)).astype(np.float32)
    return adata


def build_federation(tmp: Path) -> tuple[list[Path], Path, anndata.AnnData, anndata.AnnData]:
    """Write train/valid files for every client; return the pooled versions too."""
    rng = np.random.default_rng(SEED)
    all_genes = [f"gene{i:03d}" for i in range(N_GENES)]

    client_dirs, train_parts, valid_parts = [], [], []
    for c in range(N_CLIENTS):
        # every client is missing a couple of genes, so harmonization has work to do
        local_genes = [g for g in all_genes if not (c and int(g[-3:]) % 37 == c)]
        batches = [f"tech{c}a", f"tech{c}b"]

        train = make_client_adata(rng, local_genes, batches, CELLS_PER_CLIENT, f"c{c}t")
        valid = make_client_adata(rng, local_genes, batches, CELLS_PER_CLIENT // 3, f"c{c}v")

        d = tmp / f"data_client_{c}"
        d.mkdir(parents=True)
        train.write_h5ad(d / "train.h5ad")
        valid.write_h5ad(d / "valid.h5ad")

        client_dirs.append(d)
        train_parts.append(train)
        valid_parts.append(valid)

    server_dir = tmp / "data_server"
    server_dir.mkdir(parents=True)

    pooled_train = anndata.concat(train_parts, axis=0, join="inner")
    pooled_valid = anndata.concat(valid_parts, axis=0, join="inner")
    return client_dirs, server_dir, pooled_train, pooled_valid


def base_config(client_dirs: list[Path], server_dir: Path, **overrides) -> dict:
    config = {
        "server_folder_path": str(server_dir),
        "metadata_file": "metadata.json",
        "input_adata_file": "train.h5ad",
        "output_adata_file": "train_out.h5ad",
        "valid_adata_file": "valid.h5ad",
        "valid_output_file": "valid_out.h5ad",
    }
    config.update(overrides)
    return config


def client_config(config: dict, client_dir: Path) -> dict:
    return {**config, "client_folder_path": str(client_dir)}


def run_federated_step(step, config: dict, client_dirs: list[Path]) -> np.ndarray:
    """Client train → FedAvg mean → server aggregate → client evaluate."""
    per_client = [step.train(config=client_config(config, d)) for d in client_dirs]
    n = len(per_client)
    averaged = [np.mean([np.asarray(arrays[i]) for arrays in per_client], axis=0)
                for i in range(len(per_client[0]))]
    received = step.aggregate(config=config, arrays=averaged, num_clients=n)
    for d in client_dirs:
        step.evaluate(config=client_config(config, d), received=received)
    return received


def run_local_step(step, config: dict, client_dirs: list[Path]) -> None:
    for d in client_dirs:
        step.local(config=client_config(config, d))


def run_harmonization(harmonize, config: dict, client_dirs: list[Path]) -> list[str]:
    payloads = [harmonize.preprocessing_harmonize_client_train(
        config=client_config(config, d), partition_id=i) for i, d in enumerate(client_dirs)]
    genes_arr, meta_arr = harmonize.preprocessing_harmonize_server_aggregate(
        config=config,
        client_gene_arrays=[p[0] for p in payloads],
        client_meta_arrays=[p[1] for p in payloads],
        num_clients=len(client_dirs),
    )
    for d in client_dirs:
        harmonize.preprocessing_harmonize_client_evaluate(
            config=client_config(config, d), received_genes=genes_arr, received_metadata=meta_arr)
    return harmonize.from_array(genes_arr)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_utils_copies_are_identical():
    a = (HARMONIZATION / "app" / "utils.py").read_text()
    b = (PREPROCESSING / "app" / "utils.py").read_text()
    assert a == b, "app/utils.py has drifted between the two apps — copy one over the other"


def test_config_bool_parses_run_config_strings():
    utils = import_app_module(PREPROCESSING, "utils")
    for value in ("false", "False", "0", "no", False, 0):
        assert utils.config_bool({"k": value}, "k", True) is False, value
    for value in ("true", "True", "1", "yes", True, 1):
        assert utils.config_bool({"k": value}, "k", False) is True, value
    assert utils.config_bool({}, "missing", True) is True


def test_registry_lists_every_step():
    registry = import_app_module(PREPROCESSING, "registry")
    assert set(registry.STEPS) == {
        "filter_cells", "normalize_total", "log1p", "filter_genes", "hvg", "scale"}
    for name, step in registry.STEPS.items():
        if step.is_local:
            assert step.train is None and step.aggregate is None and step.evaluate is None, name
        else:
            assert step.train and step.aggregate and step.evaluate, name
    try:
        registry.get_step("nope")
    except ValueError as err:
        assert "Unknown preprocessing_type" in str(err)
    else:
        raise AssertionError("get_step should reject an unknown step")


def test_reindex_adata_keeps_everything_gene_indexed():
    harmonize = import_app_module(HARMONIZATION, "task_harmonize")
    rng = np.random.default_rng(SEED)

    adata = anndata.AnnData(
        X=sp.csr_matrix(rng.poisson(2.0, size=(10, 4)).astype(np.float32)),
        obs=pd.DataFrame({"tech": ["a"] * 10}, index=[f"c{i}" for i in range(10)]),
        var=pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0], "flag": [True, False, True, False]},
                         index=["g0", "g1", "g2", "g3"]),
    )
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["protein"] = rng.normal(size=(10, 3))
    adata.varm["loadings"] = rng.normal(size=(4, 2))
    adata.uns["note"] = "kept"

    target = ["g3", "gNEW", "g0"]
    out = harmonize.reindex_adata(adata, target)

    assert list(out.var_names) == target
    assert out.n_obs == adata.n_obs
    dense_in, dense_out = adata.X.toarray(), out.X.toarray()
    assert np.array_equal(dense_out[:, 0], dense_in[:, 3])
    assert np.array_equal(dense_out[:, 2], dense_in[:, 0])
    assert np.all(dense_out[:, 1] == 0), "absent genes must be zero-filled"
    assert np.array_equal(out.layers["counts"].toarray(), dense_out), "layers follow X"
    assert np.array_equal(out.obsm["protein"], adata.obsm["protein"]), "obsm must survive"
    assert np.array_equal(out.varm["loadings"][0], adata.varm["loadings"][3]), "varm follows genes"
    assert np.all(out.varm["loadings"][1] == 0)
    assert out.uns["note"] == "kept"
    assert out.var["score"].tolist()[0] == 4.0
    assert np.isnan(out.var["score"].tolist()[1]), "absent genes get NaN, not a made-up value"
    assert out.obs.equals(adata.obs)

    # dense input, and a gene order that drops columns
    dense = adata.copy()
    dense.X = dense.X.toarray()
    out_dense = harmonize.reindex_adata(dense, ["g1"])
    assert np.array_equal(out_dense.X[:, 0], dense.X[:, 1])


def test_harmonization_then_gene_selection_agrees_with_scanpy():
    """Full pipeline on a synthetic federation vs the same steps run centrally."""
    harmonize = import_app_module(HARMONIZATION, "task_harmonize")
    tmp = Path(tempfile.mkdtemp(prefix="fedprep_"))
    try:
        client_dirs, server_dir, pooled_train, pooled_valid = build_federation(tmp)

        # ---- step 1: harmonization (intersection) ----
        config = base_config(client_dirs, server_dir,
                             input_adata_file="train.h5ad",
                             output_adata_file="train_h.h5ad",
                             valid_adata_file="valid.h5ad",
                             valid_output_file="valid_h.h5ad",
                             harmonization_strategy="intersection",
                             cell_type_col="celltype", batch_col="tech")
        genes = run_harmonization(harmonize, config, client_dirs)
        assert genes == sorted(set(pooled_train.var_names)), "intersection must match the pooled genes"

        for d in client_dirs:
            out = anndata.read_h5ad(d / "train_h.h5ad")
            assert list(out.var_names) == genes
            assert "protein" in out.obsm
            assert (d / "valid_h.h5ad").exists(), "the validation file must be harmonized too"

        registry = import_app_module(PREPROCESSING, "registry")
        utils = import_app_module(PREPROCESSING, "utils")

        # ---- centralised reference ----
        central = pooled_train[:, genes].copy()
        sc.pp.filter_cells(central, min_genes=5)
        sc.pp.filter_genes(central, min_cells=10)
        central.layers["counts"] = central.X.copy()
        sc.pp.normalize_total(central, target_sum=1e4)
        sc.pp.log1p(central)
        sc.pp.highly_variable_genes(central, n_top_genes=30, batch_key="tech")
        central_hvgs = central.var_names[central.var["highly_variable"]].tolist()
        central = central[:, central_hvgs].copy()
        sc.pp.scale(central)

        # ---- federated ----
        steps = [
            ("filter_cells", {"min_genes": 5}),
            ("filter_genes", {"min_cells": 10}),
            ("normalize_total", {"target_sum": 1e4}),
            ("log1p", {}),
            ("hvg", {"n_top_genes": 30, "hvg_batch_key": "tech"}),
            ("scale", {"zero_center": "true"}),
        ]
        current, current_valid = "train_h.h5ad", "valid_h.h5ad"
        for i, (name, overrides) in enumerate(steps):
            nxt, nxt_valid = f"train_{i}.h5ad", f"valid_{i}.h5ad"
            cfg = base_config(client_dirs, server_dir, input_adata_file=current,
                              output_adata_file=nxt, valid_adata_file=current_valid,
                              valid_output_file=nxt_valid, **overrides)
            step = registry.get_step(name)
            if step.is_local:
                run_local_step(step, cfg, client_dirs)
            else:
                run_federated_step(step, cfg, client_dirs)

            # after every gene-selection step, server and clients must agree on
            # the gene list *and* on its order — later steps index genes by position
            if name in ("filter_genes", "hvg"):
                server_genes = utils.load_metadata(server_dir)["genes"]
                assert 0 < len(server_genes) < len(genes) if name == "filter_genes" \
                    else len(server_genes) == 30, f"{name} selected {len(server_genes)} genes"
                for d in client_dirs:
                    assert utils.load_metadata(d)["genes"] == server_genes, \
                        f"{name}: client and server gene lists diverge"
                    written = anndata.read_h5ad(d / nxt)
                    assert list(written.var_names) == server_genes, \
                        f"{name}: the written AnnData does not follow the metadata order"

            current, current_valid = nxt, nxt_valid

        fed_parts = [anndata.read_h5ad(d / current) for d in client_dirs]
        fed = anndata.concat(fed_parts, axis=0)
        fed_valid = [anndata.read_h5ad(d / current_valid) for d in client_dirs]

        # gene selection
        assert list(fed.var_names) == central_hvgs, "federated HVGs must equal scanpy's"
        for part in fed_parts + fed_valid:
            assert list(part.var_names) == central_hvgs

        # server and clients agree on the gene list, in the same order
        server_meta = utils.load_metadata(server_dir)
        assert server_meta["genes"] == central_hvgs
        for d in client_dirs:
            assert utils.load_metadata(d)["genes"] == server_meta["genes"]

        # cells: same set after filtering
        assert sorted(fed.obs_names) == sorted(central.obs_names)

        # values: same scaled matrix
        fed_dense = fed.X.toarray() if sp.issparse(fed.X) else np.asarray(fed.X)
        fed_df = pd.DataFrame(fed_dense, index=fed.obs_names, columns=fed.var_names)
        central_dense = central.X.toarray() if sp.issparse(central.X) else np.asarray(central.X)
        central_df = pd.DataFrame(central_dense, index=central.obs_names, columns=central.var_names)
        fed_df = fed_df.loc[central_df.index, central_df.columns]
        assert np.allclose(fed_df.values, central_df.values, rtol=1e-4, atol=1e-4), \
            f"max diff {np.abs(fed_df.values - central_df.values).max()}"

        # the validation set went through the same steps, and kept all its cells
        assert sum(v.n_obs for v in fed_valid) == pooled_valid.n_obs
        for v in fed_valid:
            assert "counts" in v.layers

        # raw counts survived the whole pipeline
        for part in fed_parts:
            counts = part.layers["counts"]
            counts = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
            assert np.allclose(counts, np.round(counts)), "the counts layer must stay integral"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_filter_genes_keeps_the_metadata_gene_order():
    """Gene order is the contract between server and clients.

    The harmonization step happens to emit a sorted list, which hides any
    re-sorting downstream; a metadata.json written by hand (custom dataset) does
    not, and then a client that re-sorts would apply every later mask to the
    wrong columns.
    """
    registry = import_app_module(PREPROCESSING, "registry")
    utils = import_app_module(PREPROCESSING, "utils")
    rng = np.random.default_rng(SEED)

    tmp = Path(tempfile.mkdtemp(prefix="fedprep_order_"))
    try:
        genes = ["zeta", "alpha", "mu", "beta", "omega"]  # deliberately unsorted
        server_dir = tmp / "data_server"
        server_dir.mkdir(parents=True)
        utils.save_metadata(server_dir, {"genes": genes, "n_genes": len(genes)})

        client_dirs = []
        for c in range(2):
            d = tmp / f"data_client_{c}"
            d.mkdir(parents=True)
            counts = rng.poisson(3.0, size=(20, len(genes))).astype(np.float32)
            counts[:, genes.index("mu")] = 0.0  # dropped by min_cells
            anndata.AnnData(
                X=sp.csr_matrix(counts),
                obs=pd.DataFrame(index=[f"c{c}_{i}" for i in range(20)]),
                var=pd.DataFrame(index=genes),
            ).write_h5ad(d / "train.h5ad")
            utils.save_metadata(d, {"genes": genes, "n_genes": len(genes)})
            client_dirs.append(d)

        config = base_config(client_dirs, server_dir, min_cells=3, valid_adata_file="")
        run_federated_step(registry.get_step("filter_genes"), config, client_dirs)

        server_genes = utils.load_metadata(server_dir)["genes"]
        assert server_genes == ["zeta", "alpha", "beta", "omega"], server_genes
        for d in client_dirs:
            assert utils.load_metadata(d)["genes"] == server_genes, \
                "client re-ordered the gene list — later masks would hit the wrong columns"
            assert list(anndata.read_h5ad(d / "train_out.h5ad").var_names) == server_genes
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_valid_chain_is_optional():
    utils = import_app_module(PREPROCESSING, "utils")
    tmp = Path(tempfile.mkdtemp(prefix="fedprep_novalid_"))
    try:
        (tmp / "data_client_0").mkdir(parents=True)
        config = {"client_folder_path": str(tmp / "data_client_0"),
                  "valid_adata_file": "valid.h5ad"}
        assert utils.valid_io(config) is None, "a missing validation file must be skipped"
        assert utils.valid_io({**config, "valid_adata_file": ""}) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hvg_pooled_matches_scanpy_and_log1p_base_is_honoured():
    hvg = import_app_module(PREPROCESSING, "task_hvg")
    rng = np.random.default_rng(SEED)

    counts = rng.poisson(2.0, size=(200, 60)).astype(np.float32)
    counts[:, ::5] += rng.poisson(10.0, size=(200, 12)).astype(np.float32)
    genes = [f"g{i:02d}" for i in range(60)]

    for base in (None, 2.0):
        adata = anndata.AnnData(X=sp.csr_matrix(counts), var=pd.DataFrame(index=genes))
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata, base=base) if base else sc.pp.log1p(adata)
        reference = adata.copy()
        sc.pp.highly_variable_genes(reference, n_top_genes=15)
        expected = set(reference.var_names[reference.var["highly_variable"]])

        adata.uns.pop("log1p", None)  # what the pipeline writes to disk
        stats = hvg.highly_variable_genes_step_1(adata, genes, base)
        df = hvg.highly_variable_genes_step_2(
            stats["sum"], stats["sum_sq"], stats["n_cells"], genes, n_top_genes=15)
        got = set(df.index[df["highly_variable"]])
        assert got == expected, f"base={base}: {len(got & expected)}/15 shared"

    # the base really matters: ignoring it changes the answer
    adata = anndata.AnnData(X=sp.csr_matrix(counts), var=pd.DataFrame(index=genes))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata, base=2.0)
    adata.uns.pop("log1p", None)
    stats_wrong = hvg.highly_variable_genes_step_1(adata, genes, None)
    stats_right = hvg.highly_variable_genes_step_1(adata, genes, 2.0)
    assert not np.allclose(stats_wrong["sum"], stats_right["sum"])


def test_scale_matches_scanpy_dense_and_sparse():
    scale = import_app_module(PREPROCESSING, "task_scale")
    rng = np.random.default_rng(SEED)
    X = rng.poisson(2.0, size=(80, 30)).astype(np.float32)
    genes = [f"g{i:02d}" for i in range(30)]

    for zero_center in (True, False):
        for max_value in (None, 3.0):
            for sparse in (True, False):
                adata = anndata.AnnData(
                    X=sp.csr_matrix(X) if sparse else X.copy(),
                    var=pd.DataFrame(index=genes),
                )
                reference = anndata.AnnData(X=X.copy(), var=pd.DataFrame(index=genes))
                sc.pp.scale(reference, zero_center=zero_center, max_value=max_value)

                gene_sum, gene_sum_sq, n_obs = scale.scale_step_1(adata)
                mean, std = scale.scale_step_2(gene_sum, gene_sum_sq, n_obs)
                scale._scale_inplace(adata, mean, std, zero_center=zero_center,
                                     max_value=max_value)

                got = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
                case = f"zero_center={zero_center} max_value={max_value} sparse={sparse}"
                assert got.shape == reference.X.shape, case
                assert np.allclose(got, reference.X, rtol=1e-4, atol=1e-4), \
                    f"{case}: max diff {np.abs(got - reference.X).max()}"


def _collect_tests(namespace) -> list:
    return [(n, f) for n, f in sorted(namespace.items())
            if n.startswith("test_") and callable(f)]


if __name__ == "__main__":
    import traceback

    failures = 0
    for name, fn in _collect_tests(dict(globals())):
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failures += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{'ALL TESTS PASSED' if not failures else f'{failures} TEST(S) FAILED'}")
    sys.exit(1 if failures else 0)
