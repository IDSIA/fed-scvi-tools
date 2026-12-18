"""Build the two federated partitions of the UVA plaque dataset.

The dataset is one .h5ad in data/uva/ with raw counts in layers["counts"] and
obs columns for the artery, the sequencing platform and the cell type (level_1).
Two partitions follow from it, and they are the point of the experiment — the
same cells split two different ways:

  by_tissue    one client per artery      (carotid, coronary, femoral, tibial)
  by_platform  one client per technology  (10x, Cel-seq2, Smart-seq2)

Each client writes train.h5ad / valid.h5ad; the framework's preprocessing apps
take it from there. Every client also gets obs["batch"] set to the category that
defines it, so one client is one batch whichever partition is in use and the run
config can name a single batch key for both — the convention the other datasets
here follow.

How the test set is built depends on UVA_TEST (see paths.py):

  random   (default) a shared test set is held out first, a stratified random 15%
           of the cells, so the two partitions are scored on exactly the same
           cells. Every site is also in the test set.
  holdout  each partition holds out one whole site: an artery in by_tissue, a
           technology in by_platform. The models never see that site, so the test
           asks how well they carry over to a new one. The site held out is
           --holdout-tissue / --holdout-platform (default: coronary, Smart-seq2;
           the smallest site when the default is not in the data).

Usage: python scripts/uva/prepare_data.py [--file NAME] [--test-fraction 0.15]
           [--holdout-tissue NAME] [--holdout-platform NAME]
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import anndata
import numpy as np
from sklearn.model_selection import train_test_split

from paths import CENTR, FED, INPUT, MODE

DATA_ROOT = INPUT          # where the input .h5ad is

#: the site each partition holds out in holdout mode, unless told otherwise
DEFAULT_HOLDOUT = {"by_tissue": "coronary", "by_platform": "Smart-seq2"}

#: scenario -> the obs columns it may be keyed on, first match wins. Several
#: spellings are accepted because the placeholder and the real dataset do not
#: have to agree on them; the categories themselves are read from the data, so
#: the client count follows the file rather than being fixed here.
PARTITIONS = {
    "by_tissue":   ("tissue_source", "arterial_bed", "tissue", "artery"),
    "by_platform": ("seq_platform", "sequencing_platform", "platform", "technology"),
}

LABELS_KEY = "level_1"     # cell type, used by scANVI and by every biological metric
COUNTS_LAYER = "counts"


def _find_input(name: str | None) -> Path:
    if name:
        path = DATA_ROOT / name
        if not path.exists():
            raise SystemExit(f"{path} not found")
        return path
    candidates = sorted(p for p in DATA_ROOT.glob("*.h5ad") if not p.name.startswith("test"))
    if not candidates:
        raise SystemExit(
            f"no .h5ad in {DATA_ROOT} — put the dataset there, or pass --file")
    if len(candidates) > 1:
        raise SystemExit(
            f"several .h5ad files in {DATA_ROOT}: {[p.name for p in candidates]}. "
            f"Pass --file to say which one.")
    return candidates[0]


def _resolve(adata: anndata.AnnData) -> dict[str, str]:
    """Map each scenario to the obs column it is keyed on, or say what is missing."""
    resolved = {}
    for scenario, candidates in PARTITIONS.items():
        found = next((c for c in candidates if c in adata.obs), None)
        if found is None:
            raise SystemExit(
                f"no obs column for the {scenario!r} partition: looked for "
                f"{list(candidates)}, the file has {list(adata.obs.columns)}. "
                f"Add one of those names to PARTITIONS in this script.")
        resolved[scenario] = found
    return resolved


def _check(adata: anndata.AnnData) -> None:
    # level_1 is optional: without it the run trains scVI and reports the batch
    # metrics only (dataset_info.json tells the later steps).
    if COUNTS_LAYER not in adata.layers:
        raise SystemExit(f"the dataset has no layers[{COUNTS_LAYER!r}]; "
                         f"layers present: {list(adata.layers)}")


def _counts_into_x(adata: anndata.AnnData) -> None:
    """Make X the counts layer, so normalisation always starts from counts.

    The preprocessing chain normalises and log-transforms X. A file that arrives
    with X already log-normalised — Seurat's convention, and how the real dataset
    is stored — would be transformed twice without any error, and the genes
    selected afterwards would be the wrong ones. Copying the counts into X here
    makes the result independent of whatever X held.

    scVI's likelihood is for integer counts. SCTransform-corrected values are not
    integers; they still train (scvi-tools warns), but the raw counts are what the
    model is designed for, so say so loudly rather than let it pass.
    """
    import scipy.sparse as sp
    counts = adata.layers[COUNTS_LAYER]
    sample = counts[: min(2000, adata.n_obs)]
    values = sample.data if sp.issparse(sample) else np.asarray(sample).ravel()
    values = values[values != 0]
    if values.size and not np.allclose(values, np.round(values)):
        frac = float(np.mean(~np.isclose(values, np.round(values))))
        print(f"  WARNING: layers[{COUNTS_LAYER!r}] is not integer ({frac:.0%} of the "
              f"non-zero entries) — likely SCTransform output. scVI models raw integer "
              f"counts; use them if you have them. Continuing with these values.")
    adata.X = counts.copy()
    print(f"  X <- layers[{COUNTS_LAYER!r}] (the chain normalises it from here)")


def _stratify(labels: np.ndarray) -> np.ndarray | None:
    """Stratify only when every class has at least two members, else None."""
    values, counts = np.unique(labels, return_counts=True)
    return labels if counts.min() >= 2 else None


def _pick_holdout(values, wanted: str | None, scenario: str) -> str:
    """The site this partition holds out: the one asked for, else the default,
    else the smallest. At least two sites must remain to federate."""
    sizes = values.value_counts()
    if len(sizes) < 3:
        raise SystemExit(f"{scenario}: only {len(sizes)} sites ({dict(sizes)}); holding one out "
                         f"leaves fewer than two to federate")
    if wanted:
        if wanted not in sizes:
            raise SystemExit(f"{scenario}: no site called {wanted!r}; the sites are {list(sizes.index)}")
        return wanted
    default = DEFAULT_HOLDOUT.get(scenario)
    if default in sizes:
        return default
    smallest = str(sizes.idxmin())
    print(f"  {scenario}: default {default!r} is not in the data, holding out the smallest "
          f"site, {smallest!r}")
    return smallest


def build(input_path: Path, test_fraction: float, seed: int, holdout: dict[str, str | None]) -> None:
    adata = anndata.read_h5ad(input_path)
    _check(adata)
    columns = _resolve(adata)
    print(f"[uva] {input_path.name}: {adata.n_obs} cells x {adata.n_vars} genes | test set: {MODE}")
    _counts_into_x(adata)
    has_labels = LABELS_KEY in adata.obs
    if not has_labels:
        print(f"  NOTE: no obs[{LABELS_KEY!r}] — scVI only; scANVI and the cell-type "
              f"metrics are skipped. Splits are random instead of stratified by cell type.")

    federated = FED
    federated.mkdir(parents=True, exist_ok=True)
    held_out: dict[str, str] = {}
    if MODE == "random":
        # One held-out test set, shared by both partitions.
        labels = adata.obs[LABELS_KEY].astype(str).to_numpy() if has_labels else None
        keep_idx, test_idx = train_test_split(
            np.arange(adata.n_obs), test_size=test_fraction, random_state=seed,
            shuffle=True, stratify=_stratify(labels) if has_labels else None)
        adata[np.sort(test_idx)].copy().write(federated / "test.h5ad")
        shared_pool = adata[np.sort(keep_idx)].copy()
        print(f"  data_federated/test.h5ad: {len(test_idx)} cells | pool for the clients: {shared_pool.n_obs}")

    for scenario, column in columns.items():
        scenario_dir = federated / scenario
        if scenario_dir.exists():
            shutil.rmtree(scenario_dir)
        (scenario_dir / "data_server").mkdir(parents=True, exist_ok=True)

        if MODE == "random":
            pool = shared_pool
        else:
            values = adata.obs[column].astype(str)
            site = _pick_holdout(values, holdout.get(scenario), scenario)
            held_out[scenario] = site
            test = adata[(values == site).to_numpy()].copy()
            test.write(scenario_dir / "test.h5ad")
            pool = adata[(values != site).to_numpy()].copy()
            print(f"\n[{scenario}] test set: all of {site!r} ({test.n_obs} cells) — no model sees it")
            if test.n_obs < 500:
                print(f"  WARNING: only {test.n_obs} test cells; the metrics will be noisy")

        groups = sorted(pool.obs[column].astype(str).unique())
        print(f"\n[{scenario}] {len(groups)} clients, one per {column}")
        for i, value in enumerate(groups):
            client = pool[pool.obs[column].astype(str) == value].copy()
            # One client is one batch, whichever partition is in use, so the run
            # config can name a single batch key for both.
            client.obs["batch"] = value

            client_labels = (client.obs[LABELS_KEY].astype(str).to_numpy()
                             if has_labels else None)
            train_idx, valid_idx = train_test_split(
                np.arange(client.n_obs), test_size=0.20, random_state=seed,
                shuffle=True, stratify=_stratify(client_labels) if has_labels else None)
            client_dir = scenario_dir / f"data_client_{i}"
            client_dir.mkdir(exist_ok=True)
            client[np.sort(train_idx)].copy().write(client_dir / "train.h5ad")
            client[np.sort(valid_idx)].copy().write(client_dir / "valid.h5ad")
            print(f"  client_{i} ({value}): {len(train_idx)} train / {len(valid_idx)} valid")

        # The centralised baseline trains on the union of the clients' cells, so it
        # is the same data seen in one place — the comparison the plots draw as a
        # reference line. Written raw; train_centralised.py preprocesses it.
        raw = CENTR / scenario / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        for part in ("train", "valid"):
            anndata.concat([anndata.read_h5ad(scenario_dir / f"data_client_{j}" / f"{part}.h5ad")
                            for j in range(len(groups))], axis=0).write(raw / f"{part}.h5ad")
        print(f"  centralised concat -> {raw}")

    # What the later steps need to know about this dataset, in one place:
    # run_all.sh skips scANVI without labels, the preprocessing collects cell types
    # only when they exist, and the evaluation needs which obs column is the batch
    # of each partition and where each partition's test set is.
    import json
    (federated / "dataset_info.json").write_text(json.dumps({
        "has_labels": has_labels,
        "labels_key": LABELS_KEY if has_labels else None,
        "partitions": columns,
        "test": {"mode": MODE, "held_out": held_out},
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=None,
                    help="dataset file name inside data/uva (default: the only .h5ad there)")
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout-tissue", default=os.environ.get("UVA_HOLDOUT_TISSUE") or None,
                    help="holdout mode: the artery to hold out (default: coronary)")
    ap.add_argument("--holdout-platform", default=os.environ.get("UVA_HOLDOUT_PLATFORM") or None,
                    help="holdout mode: the technology to hold out (default: Smart-seq2)")
    args = ap.parse_args()
    build(_find_input(args.file), args.test_fraction, args.seed,
          {"by_tissue": args.holdout_tissue, "by_platform": args.holdout_platform})
    print(f"\nDone. Next: bash scripts/uva/run_all.sh")


if __name__ == "__main__":
    main()
