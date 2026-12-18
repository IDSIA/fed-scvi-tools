"""
Download and prepare the NeurIPS 2021 CITE-seq (BMMC) dataset for federated TOTALVI.

Reference:
  Luecken et al. (2021) "A sandbox for prediction and integration of DNA, RNA,
  and proteins in single cells." NeurIPS 2021 Datasets and Benchmarks Track.
  GEO: GSE194122  |  90,261 cells × 13,953 genes × 134 proteins

Experimental design — 3 train sites + 1 held-out test site:
  Training (3 clients): s1, s2, s3
  Test (never seen):    s4

This mirrors the realistic federated use case: three institutions train a shared
TOTALVI model, a fourth institution uses it on their own data.

HVG selection is performed only on training cells to avoid leakage from s4.

Output layout:
  data/bmmc/
  ├── data_aux/bmmc_raw.h5ad           downloaded + cached
  ├── test.h5ad                        all s4 cells (held-out)
  ├── data_centralized/main/{train,valid}.h5ad   s1+s2+s3 pooled, 80/20
  └── data_federated/
      ├── main/                        non-IID: one client per site
      │   ├── data_server/
      │   ├── data_client_0/  s1  {train,valid}.h5ad
      │   ├── data_client_1/  s2  {train,valid}.h5ad
      │   └── data_client_2/  s3  {train,valid}.h5ad
      └── iid/                         random uniform split (3 clients)
"""
import gzip
import shutil
import subprocess
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

DATASET   = "bmmc"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = _PROJECT_ROOT / "data" / DATASET
AUX_DIR   = DATA_ROOT / "data_aux"

SITES_TRAIN = ["s1", "s2", "s3"]   # clients
SITE_TEST   = "s4"                  # held-out site

N_HVG      = 4000
VALID_FRAC = 0.20
N_CLIENTS  = len(SITES_TRAIN)
SEED       = 42

DOWNLOAD_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/suppl/"
    "GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz"
)

rng = np.random.default_rng(SEED)
AUX_DIR.mkdir(parents=True, exist_ok=True)

# ── cleanup previous runs ─────────────────────────────────────────────────────
for folder in [DATA_ROOT / "data_federated", DATA_ROOT / "data_centralized"]:
    if folder.exists():
        shutil.rmtree(folder)
        print(f"Deleted: {folder}")
for f in [DATA_ROOT / "test.h5ad"]:
    if f.exists():
        f.unlink()
        print(f"Deleted: {f}")

# ── download (first time only) ────────────────────────────────────────────────
cache_gz  = AUX_DIR / "bmmc_raw.h5ad.gz"
cache_raw = AUX_DIR / "bmmc_raw.h5ad"

if not cache_raw.exists():
    if not cache_gz.exists():
        print("Downloading BMMC CITE-seq (~2.2 GB, first time only)...")
        subprocess.run(
            ["wget", "-q", "--show-progress", "-O", str(cache_gz), DOWNLOAD_URL],
            check=True,
        )
        print(f"Saved compressed → {cache_gz}")
    print("Decompressing...")
    with gzip.open(cache_gz, "rb") as f_in, open(cache_raw, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"Decompressed → {cache_raw}")
else:
    print(f"Loading from cache: {cache_raw}")

adata_all = sc.read_h5ad(cache_raw)
adata_all.obs_names_make_unique()
adata_all.var_names_make_unique()
print(f"\nBMMC: {adata_all.shape}")
print(f"obs columns: {list(adata_all.obs.columns)}")
print(f"obsm keys:   {list(adata_all.obsm.keys())}")
print(f"layers:      {list(adata_all.layers.keys())}")
print(f"var columns: {list(adata_all.var.columns)}")

# ── split RNA vs ADT features ─────────────────────────────────────────────────
_MODALITY_CANDIDATES = ["feature_types", "Modality", "feature_type", "modality"]
mod_col = next((c for c in _MODALITY_CANDIDATES if c in adata_all.var.columns), None)

if mod_col is not None:
    print(f"\nFeature modality column: '{mod_col}'")
    print(f"  values: {sorted(adata_all.var[mod_col].unique())}")
    mod_vals = adata_all.var[mod_col].astype(str)
    gex_mask = mod_vals.str.contains("Gene|GEX|RNA|gex", case=False, na=False)
    adt_mask = mod_vals.str.contains("Anti|ADT|Protein|adt|antibody", case=False, na=False)
    if gex_mask.sum() == 0 or adt_mask.sum() == 0:
        print("  WARNING: modality patterns not matched, falling back to last-134 heuristic")
        adt_mask = np.zeros(adata_all.n_vars, dtype=bool)
        adt_mask[-134:] = True
        gex_mask = ~adt_mask
else:
    print("\nNo modality column in var — using heuristic: last 134 features = ADT")
    adt_mask = np.zeros(adata_all.n_vars, dtype=bool)
    adt_mask[-134:] = True
    gex_mask = ~adt_mask

adata_gex = adata_all[:, gex_mask].copy()
adata_adt = adata_all[:, adt_mask].copy()
print(f"\nGEX features: {adata_gex.n_vars}  |  ADT features: {adata_adt.n_vars}")

prot_arr = adata_adt.layers["counts"] if "counts" in adata_adt.layers else adata_adt.X
if sp.issparse(prot_arr):
    prot_arr = prot_arr.toarray()
prot_arr   = np.asarray(prot_arr, dtype=np.float32)
prot_names = list(adata_adt.var_names)
print(f"Proteins ({len(prot_names)}): {prot_names[:5]}{'...' if len(prot_names) > 5 else ''}")

# ── batch / site structure ────────────────────────────────────────────────────
BATCH_COL = "batch"
adata_all.obs["site"] = adata_all.obs[BATCH_COL].astype(str).str.extract(r"^(s\d+)", expand=False)

sites_found = sorted(adata_all.obs["site"].dropna().unique())
print(f"\nSites found: {sites_found}")
for s in sites_found:
    mask   = adata_all.obs["site"] == s
    donors = sorted(adata_all.obs.loc[mask, BATCH_COL].unique())
    tag    = "(train)" if s in SITES_TRAIN else "(TEST — held out)"
    print(f"  {s} {tag}: {mask.sum()} cells  donors={donors}")

# ── cell type column ──────────────────────────────────────────────────────────
CT_CANDIDATES = ["cell_type", "celltype", "cell_types", "leiden", "cell_type_l2"]
ct_col = next((c for c in CT_CANDIDATES if c in adata_all.obs.columns), None)
if ct_col:
    print(f"\nCell type column: '{ct_col}', {adata_all.obs[ct_col].nunique()} types")
else:
    print("\nWARNING: no cell type column — kNN transfer and silhouette will be N/A")

# ── raw RNA counts ────────────────────────────────────────────────────────────
if "counts" in adata_gex.layers:
    X_raw = adata_gex.layers["counts"]
elif adata_gex.raw is not None:
    X_raw = adata_gex.raw.X
else:
    X_raw = adata_gex.X
if not sp.issparse(X_raw):
    X_raw = sp.csr_matrix(X_raw)

# ── HVG selection — training cells only (no leakage from s4) ─────────────────
print(f"\nSelecting top {N_HVG} HVGs on training sites {SITES_TRAIN} only...")
train_cell_mask = adata_all.obs["site"].isin(SITES_TRAIN).values
adata_pool = sc.AnnData(
    X=X_raw[train_cell_mask].copy(),
    obs=adata_all.obs.loc[train_cell_mask, ["site"]].copy(),
    var=adata_gex.var[[]].copy(),
)
sc.pp.normalize_total(adata_pool, target_sum=1e4)
sc.pp.log1p(adata_pool)
sc.pp.highly_variable_genes(adata_pool, n_top_genes=N_HVG, flavor="seurat", batch_key="site")
hvg_mask  = adata_pool.var["highly_variable"].values
hvg_genes = adata_pool.var_names[hvg_mask]
print(f"HVGs: {len(hvg_genes)}")
del adata_pool
X_hvg = X_raw[:, hvg_mask]   # apply to ALL cells (including s4 for test set)

# ── build clean AnnData ───────────────────────────────────────────────────────
def _make_adata(cell_mask: np.ndarray) -> sc.AnnData:
    x          = X_hvg[cell_mask]
    raw_counts = np.round(x.toarray() if sp.issparse(x) else x).astype(np.float32)
    obs        = pd.DataFrame(index=adata_all.obs_names[cell_mask])
    obs["batch"] = adata_all.obs.loc[cell_mask, BATCH_COL].values
    if ct_col:
        obs["cell_type"] = adata_all.obs.loc[cell_mask, ct_col].values
    out = sc.AnnData(X=raw_counts, obs=obs, var=pd.DataFrame(index=hvg_genes))
    out.layers["counts"]       = raw_counts
    out.obsm["protein_counts"] = np.round(prot_arr[cell_mask]).astype(np.float32)
    out.uns["protein_names"]   = prot_names
    return out

def _save_client(client_dir: Path, cdata: sc.AnnData) -> None:
    client_dir.mkdir(parents=True, exist_ok=True)
    n       = cdata.n_obs
    idx     = rng.permutation(n)
    n_valid = max(1, int(n * VALID_FRAC))
    cdata[idx[n_valid:]].copy().write_h5ad(client_dir / "train.h5ad")
    cdata[idx[:n_valid]].copy().write_h5ad(client_dir / "valid.h5ad")
    print(f"    {client_dir.name}: {n - n_valid} train / {n_valid} valid")

# ── test set (s4, entirely held out) ─────────────────────────────────────────
print(f"\nSaving test set ({SITE_TEST})...")
test_mask  = (adata_all.obs["site"] == SITE_TEST).values
adata_test = _make_adata(test_mask)
adata_test.write_h5ad(DATA_ROOT / "test.h5ad")
print(f"  {adata_test.n_obs} cells → data/bmmc/test.h5ad")

# ── per-site training datasets ────────────────────────────────────────────────
print(f"\nBuilding training datasets for sites {SITES_TRAIN}...")
site_adata = []
for site in SITES_TRAIN:
    cell_mask = (adata_all.obs["site"] == site).values
    sa = _make_adata(cell_mask)
    site_adata.append(sa)
    print(f"  {site}: {sa.n_obs} cells")

adata_train = anndata.concat(site_adata, join="inner")

# join="inner" would silently shrink the gene set if per-site HVGs ever
# diverged — assert instead of trusting that silently.
assert adata_train.n_vars == len(hvg_genes), (
    f"gene set shrank during concat ({adata_train.n_vars} != {len(hvg_genes)}) — "
    "per-site HVGs are inconsistent; centralized/iid would NOT match federated main"
)
assert list(adata_test.var_names) == list(hvg_genes), (
    "test set genes don't match the HVG selection used for federated/centralized data"
)

# ── main: non-IID federated split (one client per site) ──────────────────────
print("\n[main] Federated split by site...")
main_dir = DATA_ROOT / "data_federated" / "main"
(main_dir / "data_server").mkdir(parents=True, exist_ok=True)
for cid, cdata in enumerate(site_adata):
    _save_client(main_dir / f"data_client_{cid}", cdata)

# ── iid: random uniform split (3 clients) ────────────────────────────────────
print("\n[iid] Random IID split...")
iid_dir = DATA_ROOT / "data_federated" / "iid"
(iid_dir / "data_server").mkdir(parents=True, exist_ok=True)
for cid, cidx in enumerate(np.array_split(rng.permutation(adata_train.n_obs), N_CLIENTS)):
    _save_client(iid_dir / f"data_client_{cid}", adata_train[cidx].copy())

# ── centralized ───────────────────────────────────────────────────────────────
print("\n[centralized] Pooled data (s1+s2+s3)...")
centr_dir = DATA_ROOT / "data_centralized" / "main"
centr_dir.mkdir(parents=True, exist_ok=True)
n     = adata_train.n_obs
idx   = rng.permutation(n)
n_val = max(1, int(n * VALID_FRAC))
adata_train[idx[n_val:]].copy().write_h5ad(centr_dir / "train.h5ad")
adata_train[idx[:n_val]].copy().write_h5ad(centr_dir / "valid.h5ad")
print(f"  {n - n_val} train / {n_val} valid")

print(
    f"\nDone."
    f"\n  Train cells: {adata_train.n_obs}  (sites {SITES_TRAIN})"
    f"\n  Test cells:  {adata_test.n_obs}   (site {SITE_TEST})"
    f"\n  HVGs:        {len(hvg_genes)}"
    f"\n  Proteins:    {len(prot_names)}"
    f"\n  Clients:     {N_CLIENTS}"
)
