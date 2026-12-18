"""Where a UVA run reads and writes, for each way of building the test set.

UVA_TEST=random   (default) 15% of the cells, at random, shared by both partitions
UVA_TEST=holdout  one whole site per partition: an artery in by_tissue, a
                  sequencing technology in by_platform

The input .h5ad is always data/uva/. The two modes write to different folders,
so running one never deletes the results of the other.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODE = os.environ.get("UVA_TEST", "random")
if MODE not in ("random", "holdout"):
    raise SystemExit(f"UVA_TEST must be 'random' or 'holdout', not {MODE!r}")

INPUT = PROJECT_ROOT / "data" / "uva"                       # the dataset itself
WORK = INPUT if MODE == "random" else INPUT / "holdout"
FED = WORK / "data_federated"                              # clients, test set, dataset_info.json
CENTR = WORK / "data_centralized"                          # the centralised baseline's data
NAME = "uva" if MODE == "random" else "uva_holdout"        # experiments/<NAME>/
EXP = PROJECT_ROOT / "experiments" / NAME
