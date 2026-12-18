import argparse
import shutil
from pathlib import Path

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, train_test_split

from utils_train import concat_raw_centralised


DATASET      = "pancreas"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = _PROJECT_ROOT / "data" / DATASET

DEMO_SCENARIO = "demo"


def _load_source():
    """Load the scIB pancreas file: X is already log-normalised, counts are in a layer.

    scVI/scANVI train on the counts layer, but the full-length protocols
    (Fluidigm C1, SMART-seq2) carry a few percent of non-integer values, which
    the negative binomial likelihood does not accept. Round once here so every
    downstream file — clients, test set, centralised concat — shares the same
    counts, and neither arm has to patch them later.
    """
    aux_dir = DATA_ROOT / "data_aux"
    adata = sc.read_h5ad(aux_dir / "pancreas_full.h5ad")

    counts = adata.layers["counts"]
    if sp.issparse(counts):
        counts = counts.copy()
        counts.data = np.round(counts.data)
    else:
        counts = np.round(np.asarray(counts))
    adata.layers["counts"] = counts.astype(np.float32)
    return adata


def _split_test(pancreas_adata, data_federated_dir):
    # held-out test set: smartseq2 + celseq2 (unseen technologies)
    query_mask       = pancreas_adata.obs["tech"].isin(["smartseq2", "celseq2"]).to_numpy()
    pancreas_no_test = pancreas_adata[~query_mask].copy()
    pancreas_test    = pancreas_adata[query_mask].copy()
    pancreas_test.write(data_federated_dir / "test.h5ad")
    return pancreas_no_test


def _write_client_split(scenario_dir, train_data, valid_data, train_techs):
    (scenario_dir / "data_server").mkdir(parents=True, exist_ok=True)
    for i, tech in enumerate(train_techs):
        client_dir = scenario_dir / f"data_client_{i}"
        client_dir.mkdir(exist_ok=True)

        train_client = train_data[train_data.obs["tech"] == tech].copy()
        valid_client = valid_data[valid_data.obs["tech"] == tech].copy()

        train_client.write(client_dir / "train.h5ad")
        valid_client.write(client_dir / "valid.h5ad")
        print(f"  client_{i} ({tech}): {train_client.n_obs} train / {valid_client.n_obs} valid")


def build_demo(pancreas_no_test, train_techs, data_federated_dir):
    """Single tech-based split — same recipe as split1's first CV fold, for the pre-tuned quick run."""
    scenario_dir = data_federated_dir / DEMO_SCENARIO
    if scenario_dir.exists():
        shutil.rmtree(scenario_dir)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, valid_idx = next(skf.split(np.arange(pancreas_no_test.n_obs), pancreas_no_test.obs["tech"]))

    train_mask = np.zeros(pancreas_no_test.n_obs, dtype=bool)
    train_mask[train_idx] = True
    train_data = pancreas_no_test[train_mask].copy()
    valid_data = pancreas_no_test[~train_mask].copy()

    print(f"\n[{DEMO_SCENARIO}] {train_data.n_obs} train / {valid_data.n_obs} valid")
    _write_client_split(scenario_dir, train_data, valid_data, train_techs)


def build_full(pancreas_no_test, train_techs, n_clients, data_federated_dir):
    """All 5 CV folds + the iid scenario, plus centralized concats — used for hyperparameter tuning."""
    skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.arange(pancreas_no_test.n_obs), pancreas_no_test.obs["tech"]))

    for fold_idx, (train_idx, valid_idx) in enumerate(folds, start=1):
        split_dir = data_federated_dir / f"split{fold_idx}"

        train_mask = np.zeros(pancreas_no_test.n_obs, dtype=bool)
        train_mask[train_idx] = True
        train_data = pancreas_no_test[train_mask].copy()
        valid_data = pancreas_no_test[~train_mask].copy()

        print(f"\n[split{fold_idx}] {train_data.n_obs} train / {valid_data.n_obs} valid")
        _write_client_split(split_dir, train_data, valid_data, train_techs)

    # ── iid: uniform random partitioning (sanity check) ──────────────────────────
    iid_dir = data_federated_dir / "iid"
    (iid_dir / "data_server").mkdir(parents=True, exist_ok=True)

    rng           = np.random.default_rng(42)
    all_idx       = rng.permutation(pancreas_no_test.n_obs)
    client_splits = np.array_split(all_idx, n_clients)

    print(f"\n[iid] uniform random partitioning ({n_clients} clients)")
    for i, idx in enumerate(client_splits):
        client_dir = iid_dir / f"data_client_{i}"
        client_dir.mkdir(exist_ok=True)

        client_data  = pancreas_no_test[idx].copy()
        c_train_idx, c_valid_idx = train_test_split(
            np.arange(len(idx)), test_size=0.20, random_state=42, shuffle=True
        )
        client_data[c_train_idx].write(client_dir / "train.h5ad")
        client_data[c_valid_idx].write(client_dir / "valid.h5ad")
        print(f"  client_{i}: {len(c_train_idx)} train / {len(c_valid_idx)} valid")

    # ── centralized raw concat (no preprocessing) ─────────────────────────────────
    centr_root = DATA_ROOT / "data_centralized"
    for split in ["split1", "split2", "split3", "split4", "split5", "iid"]:
        print(f"\n[centralized concat — {split}]")
        concat_raw_centralised(
            scenario_dir=str(data_federated_dir / split),
            save_dir=str(centr_root / split),
        )




def _stratify(labels):
    """Stratify on cell type only when every class has at least two cells."""
    _, counts = np.unique(labels, return_counts=True)
    return labels if counts.min() >= 2 else None


def build_val15(pancreas_no_test, train_techs, data_federated_dir, frac=0.15, seed=42):
    """One client per technology, each keeping *frac* of its own cells as validation.

    The validation set is therefore drawn from the same technologies the model
    trains on. Single split, no CV; the centralised concat is written alongside so
    the baseline trains on exactly the union of these clients' cells.
    """
    scenario_dir = data_federated_dir / "val15"
    if scenario_dir.exists():
        shutil.rmtree(scenario_dir)
    (scenario_dir / "data_server").mkdir(parents=True)

    print(f"\n[val15] {len(train_techs)} clients, {frac:.0%} of each client held out")
    for i, tech in enumerate(train_techs):
        cells = pancreas_no_test[pancreas_no_test.obs["tech"] == tech].copy()
        labels = cells.obs["celltype"].astype(str).to_numpy()
        tr, va = train_test_split(np.arange(cells.n_obs), test_size=frac,
                                  random_state=seed, shuffle=True, stratify=_stratify(labels))
        client_dir = scenario_dir / f"data_client_{i}"
        client_dir.mkdir()
        cells[np.sort(tr)].copy().write(client_dir / "train.h5ad")
        cells[np.sort(va)].copy().write(client_dir / "valid.h5ad")
        print(f"  client_{i} ({tech}): {len(tr)} train / {len(va)} valid")

    concat_raw_centralised(scenario_dir=str(scenario_dir),
                           save_dir=str(DATA_ROOT / "data_centralized" / "val15"),
                           n_clients=len(train_techs))


def build_valclient(pancreas_no_test, train_techs, data_federated_dir, valid_tech):
    """One technology is the validation set; the others train on all their cells.

    Every training client carries the same copy of the held-out technology as its
    valid.h5ad, so the server's cell-weighted mean of the clients' validation
    losses is exactly the loss on that technology. No client ever trains on it:
    like the two test technologies, it gets a batch slot that is never updated —
    the same zero-shot treatment, applied during training instead of after it.
    """
    others = [t for t in train_techs if t != valid_tech]
    assert len(others) == len(train_techs) - 1, f"{valid_tech!r} is not a training technology"
    scenario_dir = data_federated_dir / f"valclient_{valid_tech}"
    if scenario_dir.exists():
        shutil.rmtree(scenario_dir)
    (scenario_dir / "data_server").mkdir(parents=True)

    valid_cells = pancreas_no_test[pancreas_no_test.obs["tech"] == valid_tech].copy()
    print(f"\n[valclient_{valid_tech}] {len(others)} training clients; "
          f"validation = all {valid_cells.n_obs} {valid_tech} cells, on every client")
    train_parts = []
    for i, tech in enumerate(others):
        cells = pancreas_no_test[pancreas_no_test.obs["tech"] == tech].copy()
        client_dir = scenario_dir / f"data_client_{i}"
        client_dir.mkdir()
        cells.write(client_dir / "train.h5ad")
        valid_cells.write(client_dir / "valid.h5ad")
        train_parts.append(cells)
        print(f"  client_{i} ({tech}): {cells.n_obs} train / {valid_cells.n_obs} valid ({valid_tech})")

    # The centralised concat by hand: the generic helper would stack the six
    # identical copies of the validation set.
    raw = DATA_ROOT / "data_centralized" / f"valclient_{valid_tech}" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    anndata_concat = sc.concat(train_parts, axis=0)
    anndata_concat.write(raw / "train.h5ad")
    valid_cells.write(raw / "valid.h5ad")
    print(f"  centralised concat -> {raw}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and prepare the pancreas reference dataset.")
    parser.add_argument(
        "--full", action="store_true",
        help="Build the full 5-fold CV + iid sweep used for hyperparameter tuning (large, "
             "several GB, several minutes). Default: build a single 'demo' split only — "
             "same recipe as split1's first fold, enough for the pre-tuned quick run.",
    )
    parser.add_argument(
        "--design", choices=("val15", "valclient"), default=None,
        help="Instead of the CV splits: 'val15' keeps 15%% of every client as validation; "
             "'valclient' holds one whole technology out as the validation set "
             "(--valid-tech, random among the training technologies by default). "
             "Builds only that scenario, leaves everything else in place.",
    )
    parser.add_argument("--valid-tech", default=None,
                        help="the technology held out for validation (valclient design)")
    parser.add_argument("--valid-frac", type=float, default=0.15,
                        help="validation fraction per client (val15 design)")
    args = parser.parse_args()

    data_federated_dir = DATA_ROOT / "data_federated"

    if args.full and args.design:
        parser.error("--full rebuilds the CV splits; --design adds one scenario. Not both.")

    if args.full:
        for folder in [DATA_ROOT / "data_federated", DATA_ROOT / "data_centralized"]:
            if folder.exists() and folder.is_dir():
                shutil.rmtree(folder)
                print(f"Deleted folder: {folder}")

    data_federated_dir.mkdir(parents=True, exist_ok=True)

    for file in ["loss.png", "global_loss.csv", "global_loss.npy"]:
        path = _PROJECT_ROOT / file
        if path.exists() and path.is_file():
            path.unlink()
            print(f"Deleted file: {path}")

    pancreas_adata   = _load_source()
    pancreas_no_test = _split_test(pancreas_adata, data_federated_dir)

    techs       = pancreas_adata.obs["tech"].unique().tolist()
    train_techs = sorted([t for t in techs if t not in ["smartseq2", "celseq2"]])
    n_clients   = len(train_techs)  # 7

    print(f"No-test pool: {pancreas_no_test.n_obs} cells | Clients: {n_clients}")

    if args.design == "val15":
        build_val15(pancreas_no_test, train_techs, data_federated_dir, frac=args.valid_frac)
    elif args.design == "valclient":
        valid_tech = args.valid_tech or str(np.random.default_rng(42).choice(train_techs))
        build_valclient(pancreas_no_test, train_techs, data_federated_dir, valid_tech)
    elif args.full:
        build_full(pancreas_no_test, train_techs, n_clients, data_federated_dir)
    else:
        build_demo(pancreas_no_test, train_techs, data_federated_dir)
