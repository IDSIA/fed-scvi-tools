"""
Build the centralised data for a federated split, from the federated clients.

  train = union of the clients' train.h5ad
  valid = union of the clients' valid.h5ad
  test  = the held-out site s4 (data/bmmc_multiome/test.h5ad), shared by both

so the centralised baseline trains on exactly the cells the federation trains
on and is validated and evaluated on exactly the same cells. The previous
data_centralized/main was a fresh random split of the pooled cells instead:
7556 of the 9404 federated validation cells sat in its training set, so scoring
it on the federated query cells would have scored it largely on cells it had
trained on.

For mosaic the union keeps each client's zeroed modality, so the centralised
model faces the same mosaic structure, only pooled.

Usage: python make_centralised.py --scenario main|mosaic
"""
import argparse
import json
from pathlib import Path

import anndata

_ROOT = Path(__file__).resolve().parents[2]
DATA = _ROOT / "data" / "bmmc_multiome"
N_CLIENTS = 3


def build(data_root: Path, scenario: str) -> None:
    """Write data_root/data_centralized/<scenario>/ from data_root/data_federated/<scenario>/."""
    fed = data_root / "data_federated" / scenario
    out = data_root / "data_centralized" / scenario
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid"):
        parts = [anndata.read_h5ad(fed / f"data_client_{c}" / f"{split}.h5ad") for c in range(N_CLIENTS)]
        for c, p in enumerate(parts):
            p.obs["client"] = str(c)
        pooled = anndata.concat(parts, join="inner", merge="same")
        assert pooled.obs_names.is_unique, f"duplicate cells across clients in {split}"
        assert list(pooled.var_names) == list(parts[0].var_names), "feature order changed"
        assert "feature_types" in pooled.var.columns, "feature_types lost in concat"
        pooled.write_h5ad(out / f"{split}.h5ad")
        print(f"  {split}: {pooled.n_obs} cells from {N_CLIENTS} clients -> {out / f'{split}.h5ad'}")

    train = set(anndata.read_h5ad(out / "train.h5ad", backed="r").obs_names)
    valid = set(anndata.read_h5ad(out / "valid.h5ad", backed="r").obs_names)
    assert not (train & valid), "train and valid overlap"
    test_path = data_root / "test.h5ad"
    if test_path.exists():
        test = set(anndata.read_h5ad(test_path, backed="r").obs_names)
        assert not (train & test) and not (valid & test), "test overlaps train or valid"
        print(f"  no overlap between train / valid / test ({len(test)} test cells, site s4)")
    (out / "metadata.json").write_text((fed / "data_server" / "metadata.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--scenario", choices=("main", "mosaic"), required=True)
    args = parser.parse_args()
    build(DATA, args.scenario)


if __name__ == "__main__":
    main()
