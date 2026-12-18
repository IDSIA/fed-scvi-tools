"""
Download and prepare the NeurIPS 2021 Multiome (BMMC) dataset for federated MultiVI.

Reference:
  Luecken et al. (2021) "A sandbox for prediction and integration of DNA, RNA,
  and proteins in single cells." NeurIPS 2021 Datasets and Benchmarks Track.
  GEO: GSE194122  |  69,249 cells x 13,431 genes + 116,490 ATAC peaks

This is the sibling of the CITE-seq file used for TOTALVI: same donors, same
sites, same obs/var layout — so the federated protocol is identical and the two
architectures are compared on the same tissue.

Experimental design — 3 train sites + 1 held-out test site:
  Training (3 clients): s1, s2, s3
  Test (never seen):    s4

Feature selection happens on training cells only, to avoid leakage from s4.
MultiVI slices the feature axis by position, so the output always holds the RNA
features first and the ATAC regions after them.

Output layout:
  data/bmmc_multiome/
  |- data_aux/bmmc_multiome_raw.h5ad          downloaded + cached
  |- test.h5ad                                all s4 cells (held-out)
  |- data_centralized/main/{train,valid}.h5ad s1+s2+s3 pooled, 80/20
  |- data_federated/
     |- main/                                 non-IID: one client per site
     |  |- data_server/metadata.json
     |  |- data_client_0/  s1  {train,valid}.h5ad
     |  |- data_client_1/  s2  {train,valid}.h5ad
     |  |- data_client_2/  s3  {train,valid}.h5ad
     |- iid/                                  random uniform split (3 clients)
"""
import argparse
import sys
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

DATASET       = "bmmc_multiome"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT     = _PROJECT_ROOT / "data" / DATASET
AUX_DIR       = DATA_ROOT / "data_aux"

SITES_TRAIN = ["s1", "s2", "s3"]   # clients
SITE_TEST   = "s4"                 # held-out site

VALID_FRAC = 0.20
N_CLIENTS  = len(SITES_TRAIN)
SEED       = 42

DOWNLOAD_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/suppl/"
    "GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz"
)

RNA_LABELS  = {"GEX", "Gene Expression", "RNA"}
ATAC_LABELS = {"ATAC", "Peaks", "Chromatin Accessibility"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--n-hvg", type=int, default=4000,
                   help="RNA features kept (batch-aware HVG on the training sites)")
    p.add_argument("--n-peaks", type=int, default=20000,
                   help="ATAC regions kept; the full 116k is far too slow for 150 federated rounds")
    p.add_argument("--min-cell-frac", type=float, default=0.01,
                   help="drop regions accessible in fewer than this fraction of training cells")
    return p.parse_args()


def download_raw() -> Path:
    """Download and decompress once; later runs reuse the cache."""
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    cache_gz  = AUX_DIR / "bmmc_multiome_raw.h5ad.gz"
    cache_raw = AUX_DIR / "bmmc_multiome_raw.h5ad"

    if cache_raw.exists():
        print(f"Loading from cache: {cache_raw}")
        return cache_raw

    if not cache_gz.exists():
        print("Downloading BMMC Multiome (~2.7 GB, first time only)...")
        subprocess.run(["wget", "-q", "--show-progress", "-O", str(cache_gz), DOWNLOAD_URL],
                       check=True)
        print(f"Saved compressed -> {cache_gz}")

    print("Decompressing...")
    with gzip.open(cache_gz, "rb") as f_in, open(cache_raw, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"Decompressed -> {cache_raw}")
    return cache_raw


def modality_masks(adata: anndata.AnnData) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks over var: RNA features and ATAC regions."""
    if "feature_types" not in adata.var.columns:
        raise ValueError(
            "var has no 'feature_types' column, so RNA and ATAC cannot be told apart; "
            f"columns present: {list(adata.var.columns)}"
        )
    types = adata.var["feature_types"].astype(str)
    rna  = types.isin(RNA_LABELS).to_numpy()
    atac = types.isin(ATAC_LABELS).to_numpy()
    unknown = set(types[~(rna | atac)].unique())
    if unknown:
        raise ValueError(f"unexpected values in var['feature_types']: {sorted(unknown)}")
    if not rna.any() or not atac.any():
        raise ValueError(f"expected both modalities, got {rna.sum()} RNA and {atac.sum()} ATAC")
    return rna, atac


def raw_counts(adata: anndata.AnnData) -> sp.csr_matrix:
    """Raw counts as a sparse matrix: X in these files is normalised."""
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    return X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)


def select_rna(counts: sp.csr_matrix, var_names: pd.Index, sites: pd.Series,
               train_mask: np.ndarray, n_hvg: int) -> np.ndarray:
    """Batch-aware HVG selection on the training cells only (indices into var)."""
    print(f"\nSelecting {n_hvg} RNA features on {SITES_TRAIN} (batch-aware)...")
    pool = anndata.AnnData(
        X=counts[train_mask].copy(),
        obs=pd.DataFrame({"site": sites[train_mask].to_numpy()},
                         index=pd.RangeIndex(int(train_mask.sum())).astype(str)),
        var=pd.DataFrame(index=var_names),
    )
    sc.pp.normalize_total(pool, target_sum=1e4)
    sc.pp.log1p(pool)
    sc.pp.highly_variable_genes(pool, n_top_genes=n_hvg, flavor="seurat", batch_key="site")
    keep = np.flatnonzero(pool.var["highly_variable"].to_numpy())
    print(f"  RNA features kept: {len(keep)}")
    return keep


def select_atac(counts: sp.csr_matrix, train_mask: np.ndarray,
                n_peaks: int, min_cell_frac: float) -> np.ndarray:
    """Most accessible regions among those passing a minimum-prevalence filter.

    Accessibility is binary for the model (MultiVI puts a Bernoulli on the ATAC
    block), so a region is described by the number of cells it is open in: rare
    regions carry almost no signal and the full 116k peaks make a 150-round
    federated run impractical.
    """
    n_train = int(train_mask.sum())
    min_cells = max(1, int(round(min_cell_frac * n_train)))
    print(f"\nSelecting {n_peaks} ATAC regions "
          f"(open in >= {min_cells} of {n_train} training cells)...")

    open_in = np.asarray((counts[train_mask] > 0).sum(axis=0)).ravel()
    eligible = np.flatnonzero(open_in >= min_cells)
    print(f"  regions passing the prevalence filter: {len(eligible)}")
    if len(eligible) <= n_peaks:
        keep = eligible
    else:
        keep = eligible[np.argsort(open_in[eligible])[::-1][:n_peaks]]
    keep = np.sort(keep)
    print(f"  ATAC regions kept: {len(keep)} "
          f"(open in {open_in[keep].min()}-{open_in[keep].max()} training cells)")
    return keep


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(SEED)

    for folder in [DATA_ROOT / "data_federated", DATA_ROOT / "data_centralized"]:
        if folder.exists():
            shutil.rmtree(folder)
            print(f"Deleted: {folder}")
    if (DATA_ROOT / "test.h5ad").exists():
        (DATA_ROOT / "test.h5ad").unlink()

    adata_all = sc.read_h5ad(download_raw())
    adata_all.obs_names_make_unique()
    adata_all.var_names_make_unique()
    print(f"\nBMMC Multiome: {adata_all.shape}")
    print(f"obs columns: {list(adata_all.obs.columns)}")
    print(f"var columns: {list(adata_all.var.columns)}")
    print(f"layers:      {list(adata_all.layers.keys())}")

    rna_mask, atac_mask = modality_masks(adata_all)
    print(f"\nRNA features: {rna_mask.sum()}  |  ATAC regions: {atac_mask.sum()}")

    # ── site / batch structure ────────────────────────────────────────────────
    BATCH_COL = "batch"
    sites = adata_all.obs[BATCH_COL].astype(str).str.extract(r"^(s\d+)", expand=False)
    adata_all.obs["site"] = sites
    print(f"\nSites found: {sorted(sites.dropna().unique())}")
    for s in sorted(sites.dropna().unique()):
        mask = (sites == s).to_numpy()
        tag = "(train)" if s in SITES_TRAIN else "(TEST — held out)"
        print(f"  {s} {tag}: {mask.sum()} cells  "
              f"donors={sorted(adata_all.obs.loc[mask, BATCH_COL].unique())}")

    ct_col = next((c for c in ("cell_type", "celltype", "l2_cell_type") 
                   if c in adata_all.obs.columns), None)
    print(f"\nCell type column: {ct_col!r}"
          f"{f' ({adata_all.obs[ct_col].nunique()} types)' if ct_col else ' — none found'}")

    # ── feature selection on the training sites only ──────────────────────────
    # csc for the column slicing (the matrix has hundreds of millions of nonzeros,
    # and slicing columns out of csr is what makes this step slow), csr afterwards
    # because everything else selects rows.
    counts_csc = raw_counts(adata_all).tocsc()
    train_mask = sites.isin(SITES_TRAIN).to_numpy()

    rna_idx_all  = np.flatnonzero(rna_mask)
    atac_idx_all = np.flatnonzero(atac_mask)
    rna_keep  = rna_idx_all[select_rna(counts_csc[:, rna_idx_all].tocsr(),
                                       adata_all.var_names[rna_idx_all],
                                       sites, train_mask, args.n_hvg)]
    atac_keep = atac_idx_all[select_atac(counts_csc[:, atac_idx_all].tocsr(), train_mask,
                                         args.n_peaks, args.min_cell_frac)]

    # RNA first, ATAC after: MultiVI slices the feature axis by position
    feature_idx = np.concatenate([rna_keep, atac_keep])
    n_rna, n_atac = len(rna_keep), len(atac_keep)
    counts_sel = counts_csc[:, feature_idx].tocsr()
    del counts_csc
    var_out = pd.DataFrame(
        {"feature_types": ["GEX"] * n_rna + ["ATAC"] * n_atac},
        index=adata_all.var_names[feature_idx],
    )

    def make_adata(cell_mask: np.ndarray) -> anndata.AnnData:
        x = counts_sel[cell_mask]
        x.data = np.round(x.data).astype(np.float32)
        obs = pd.DataFrame(index=adata_all.obs_names[cell_mask])
        obs["batch"] = adata_all.obs.loc[cell_mask, BATCH_COL].to_numpy()
        if ct_col:
            obs["cell_type"] = adata_all.obs.loc[cell_mask, ct_col].to_numpy()
        out = anndata.AnnData(X=x.copy(), obs=obs, var=var_out.copy())
        out.layers["counts"] = x.copy()
        return out

    def save_client(client_dir: Path, cdata: anndata.AnnData) -> None:
        client_dir.mkdir(parents=True, exist_ok=True)
        idx = rng.permutation(cdata.n_obs)
        n_valid = max(1, int(cdata.n_obs * VALID_FRAC))
        cdata[idx[n_valid:]].copy().write_h5ad(client_dir / "train.h5ad")
        cdata[idx[:n_valid]].copy().write_h5ad(client_dir / "valid.h5ad")
        print(f"    {client_dir.name}: {cdata.n_obs - n_valid} train / {n_valid} valid")

    # ── held-out test site ────────────────────────────────────────────────────
    print(f"\nSaving test set ({SITE_TEST})...")
    adata_test = make_adata((sites == SITE_TEST).to_numpy())
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    adata_test.write_h5ad(DATA_ROOT / "test.h5ad")
    print(f"  {adata_test.n_obs} cells -> {DATA_ROOT / 'test.h5ad'}")

    # ── per-site clients ──────────────────────────────────────────────────────
    print(f"\nBuilding training datasets for sites {SITES_TRAIN}...")
    site_adata = []
    for site in SITES_TRAIN:
        sa = make_adata((sites == site).to_numpy())
        site_adata.append(sa)
        print(f"  {site}: {sa.n_obs} cells")
    # merge="same" keeps feature_types: concat drops var columns by default, and
    # without it the centralized and iid files would lose the RNA/ATAC labelling
    # that the training app checks the feature order against.
    adata_train = anndata.concat(site_adata, join="inner", merge="same")
    assert adata_train.n_vars == n_rna + n_atac, "the feature set changed during concat"
    assert "feature_types" in adata_train.var.columns, "feature_types lost during concat"

    print("\n[main] Federated split by site...")
    main_dir = DATA_ROOT / "data_federated" / "main"
    for cid, cdata in enumerate(site_adata):
        save_client(main_dir / f"data_client_{cid}", cdata)

    print("\n[iid] Random IID split...")
    iid_dir = DATA_ROOT / "data_federated" / "iid"
    for cid, cidx in enumerate(np.array_split(rng.permutation(adata_train.n_obs), N_CLIENTS)):
        save_client(iid_dir / f"data_client_{cid}", adata_train[cidx].copy())

    # The centralised data is NOT a fresh split of the pooled cells: it is the
    # union of the clients' train and the union of their valid, written by
    # make_centralised.py once metadata.json exists (below). A fresh split put
    # 7556 of the 9404 federated validation cells into the centralised training
    # set, so the baseline would have been scored on cells it had trained on.

    # ── metadata.json: the contract between the data and the training app ─────
    metadata = {
        "genes":           list(var_out.index),
        "n_genes":         n_rna + n_atac,
        "n_rna_genes":     n_rna,
        "n_atac_regions":  n_atac,
        "batch_labels":    sorted(adata_train.obs["batch"].astype(str).unique()),
        "n_batches":       adata_train.obs["batch"].nunique(),
    }
    if ct_col:
        metadata["cell_types"] = sorted(adata_train.obs["cell_type"].astype(str).unique())
        metadata["n_cell_types"] = len(metadata["cell_types"])
    payload = json.dumps(metadata, indent=2)

    for scenario_dir in (main_dir, iid_dir):
        (scenario_dir / "data_server").mkdir(parents=True, exist_ok=True)
        (scenario_dir / "data_server" / "metadata.json").write_text(payload)
        for cid in range(N_CLIENTS):
            (scenario_dir / f"data_client_{cid}" / "metadata.json").write_text(payload)

    # in-process and against this script's DATA_ROOT, so a run on another data
    # root (the tests use a temporary one) never writes into the real data
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_centralised import build as build_centralised
    build_centralised(DATA_ROOT, "main")

    print(
        f"\nDone."
        f"\n  Train cells:   {adata_train.n_obs}  (sites {SITES_TRAIN})"
        f"\n  Test cells:    {adata_test.n_obs}   (site {SITE_TEST})"
        f"\n  RNA features:  {n_rna}"
        f"\n  ATAC regions:  {n_atac}"
        f"\n  Batches:       {metadata['n_batches']}"
        f"\n  Clients:       {N_CLIENTS}"
    )


if __name__ == "__main__":
    main()
