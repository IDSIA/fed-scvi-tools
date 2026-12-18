#!/usr/bin/env bash
# UVA plaque dataset, end to end — one command.
#
#   1. put the dataset in data/uva/ (one .h5ad: counts in layers["counts"],
#      obs["tissue_source"], obs["seq_platform"], and the cell type in obs["level_1"])
#   2. conda activate fed-env
#   3. bash scripts/uva/run_all.sh
#
# For each of the two partitions (by tissue, by platform) it trains three kinds of
# scVI model — centralised, federated with FedAvg, and one per client alone — then
# scores every one of them on the held-out cells with every metric and draws the
# summary figure: experiments/uva/plots/summary.png.
# Without obs["level_1"] it still runs; the cell-type metrics come out as n/a.
#
# Usage: bash scripts/uva/run_all.sh [--holdout] [rounds]
#   --holdout  test on one whole site the models never see — an artery in the
#              by-tissue partition, a technology in the by-platform one —
#              instead of a random 15% of the cells. Default sites: coronary and
#              Smart-seq2; UVA_HOLDOUT_TISSUE / UVA_HOLDOUT_PLATFORM change them.
#              Results go to experiments/uva_holdout/, so the random-test run in
#              experiments/uva/ is left alone.
#   rounds     override the training budget (federated rounds, and epochs for the
#              centralised and single-client models) — for a quick check that
#              everything runs, not for results. Default: the profile's budget.
#
# Every run starts from scratch: the partitions, the preprocessed data and the
# results of an earlier run of the same kind are deleted first, so nothing stale
# is ever reused.
set -uo pipefail

ROUNDS=""
UVA_TEST=random
for arg in "$@"; do
  case "$arg" in
    --holdout) UVA_TEST=holdout ;;
    ''|*[!0-9]*) echo "unknown argument: $arg (usage: run_all.sh [--holdout] [rounds])"; exit 1 ;;
    *) ROUNDS="$arg" ;;
  esac
done
export UVA_TEST
if [ "$UVA_TEST" = holdout ]; then WORK=data/uva/holdout; EXPD=experiments/uva_holdout
else WORK=data/uva; EXPD=experiments/uva; fi
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

say()  { echo ""; echo "============================================================"; echo "  $*"; echo "============================================================"; }
fail() { echo ""; echo "ERROR: $*"; exit 1; }

# The simulations reserve a share of a GPU per client. Without one, Ray waits for a
# resource that never comes and the run hangs without an error — so say it up front.
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  fail "no CUDA GPU visible to PyTorch. The federated simulation needs one (it would hang, not fail). Run on a machine with an NVIDIA GPU, inside the fed-env environment."
fi

# ── 1. data — always from scratch ────────────────────────────────────────────
# A reused split or model from an earlier run (another dataset, another budget)
# would be picked up silently by the steps below, so clear all of it first.
say "1/5  preparing the two partitions, test set: $UVA_TEST (earlier results of this kind are cleared)"
rm -rf "$WORK/data_federated" "$WORK/data_centralized" "$EXPD"
python scripts/uva/prepare_data.py || fail "data preparation failed (see the message above)"

# One supernode per client: the federation follows the number of clients each
# partition actually has. These are the sizes declared in the Flower apps.
federation_for() {
  case "$1" in
    2) echo local-simulation-2 ;;
    3) echo local-simulation-3 ;;
    4) echo local-simulation-4 ;;
    6) echo local-simulation-6 ;;
    7) echo local-simulation ;;
    *) echo "" ;;
  esac
}

# ── 2. federated (FedAvg) — also runs the federated preprocessing ────────────
for scenario in by_tissue by_platform; do
  n=$(ls -d "$WORK/data_federated/$scenario"/data_client_* 2>/dev/null | wc -l | tr -d ' ')
  fed=$(federation_for "$n")
  [ -n "$fed" ] || fail "$scenario has $n clients; the Flower apps declare federations for 2, 3, 4, 6 and 7. Add a [tool.flwr.federations.local-simulation-$n] section to the three pyproject.toml files under federated_apps/."
  say "2/5  $scenario: federated scVI, FedAvg ($n clients)"
  python scripts/train.py --dataset uva --model scvi --mode pretuned --strategies fedavg \
    --scenario "$scenario" --federation "$fed" --n-clients "$n" \
    ${ROUNDS:+--rounds "$ROUNDS"} || fail "federated training failed on $scenario"
done

# ── 3. centralised ───────────────────────────────────────────────────────────
say "3/5  centralised scVI"
UVA_MAX_EPOCHS="${ROUNDS:-400}" python scripts/uva/train_centralised.py \
  || fail "centralised training failed"

# ── 4. each client alone ─────────────────────────────────────────────────────
say "4/5  scVI on each client alone"
UVA_MAX_EPOCHS="${ROUNDS:-400}" python scripts/uva/train_single_clients.py \
  || fail "single-client training failed"

# ── 5. metrics and figures ───────────────────────────────────────────────────
say "5/5  metrics on the held-out cells, and the figures"
UVA_QUERY_EPOCHS="${ROUNDS:-200}" python scripts/uva/evaluate_all.py || fail "evaluation failed"
python scripts/uva/plot_summary.py || fail "summary figure failed"
python scripts/uva/plot_losses.py > /dev/null 2>&1 || echo "  (loss figure skipped)"

echo ""
echo "Done."
echo "  summary figure:  $EXPD/plots/summary.png"
echo "  all numbers:     $EXPD/metrics.json"
echo "  loss curves:     $EXPD/plots/losses.png"
