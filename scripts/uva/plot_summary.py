"""The summary figure: centralised, federated and single-client scVI, every metric.

One panel per partition (by tissue, by platform). In each: rows are metrics,
grouped into biological conservation and batch correction; columns are the
centralised model and the federated one (FedAvg) — "all clients" — then each
single-client model on its own — "each client alone". Darker is better for every metric; a grey "n/a" cell is a
metric that is undefined here (no cell-type labels, or no isolated label).

Usage: python scripts/uva/plot_summary.py
Reads experiments/uva/metrics.json (evaluate_all.py); writes
experiments/uva/plots/summary.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import EXP  # noqa: E402

GROUPS = [
    ("Biological\nconservation", ["NMI", "ARI", "ASW_CT", "KNN_Acc", "ILF1", "ILS"]),
    ("Batch\ncorrection",        ["ASW_B", "EBM", "GC"]),
]
PRETTY = {"NMI": "NMI", "ARI": "ARI", "ASW_CT": "ASW cell type", "KNN_Acc": "kNN acc.",
          "ILF1": "Isolated F1", "ILS": "Isolated ASW", "ASW_B": "ASW batch",
          "EBM": "Batch entropy", "GC": "Graph conn."}
TITLES = {"by_tissue": "Split by tissue — one client per artery",
          "by_platform": "Split by platform — one client per sequencing technology"}
INK, MUTED, RULE, NA = "#22201e", "#7a7672", "#d9d5d0", "#eeeceb"
CMAP = LinearSegmentedColormap.from_list("score", ["#cfe0f3", "#2a78d6", "#0b2f66"])
NORM = Normalize(0, 1)


def cell(ax, x, y, value, sd=None, w=0.94, h=0.86):
    if value is None or np.isnan(value):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, color=NA, lw=0))
        ax.text(x, y, "n/a", ha="center", va="center", fontsize=9, color=MUTED)
        return
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, color=CMAP(NORM(value)), lw=0))
    ink = "white" if value > 0.45 else INK
    if sd is None:
        ax.text(x, y, f"{value:.3f}", ha="center", va="center", fontsize=10, color=ink)
    else:
        ax.text(x, y + 0.13, f"{value:.3f}", ha="center", va="center", fontsize=10, color=ink)
        ax.text(x, y - 0.22, f"± {sd:.3f}", ha="center", va="center", fontsize=7.5, color=ink)


def panel(ax, res, metric_rows, title):
    models, clients = res["models"], res["clients"]
    names = list(clients)
    x_all = [0.0, 1.0]
    x_cl = [2.45 + i for i in range(len(names))]
    for row, (y, key) in enumerate(metric_rows):
        if key is None:
            continue
        for x, model in zip(x_all, ("Centralised", "FedAvg")):
            cell(ax, x, y, models.get(model, {}).get(key, np.nan))
        vals = [clients[n].get(key, np.nan) for n in names]
        for x, v in zip(x_cl, vals):
            cell(ax, x, y, v)

    top = max(y for y, k in metric_rows if k is not None) + 0.75
    # column headers
    for x, lab in zip(x_all, ("Centralised", "Federated\n(FedAvg)")):
        ax.text(x, top + 0.35, lab, ha="center", va="bottom", fontsize=9.5, color=INK, weight="bold")
    for x, n in zip(x_cl, names):
        ax.text(x, top + 0.35, n, ha="center", va="bottom", fontsize=9.5, color=INK, weight="bold")
    # group headers with rules
    span = top + 1.35
    ax.plot([-0.47, 1.47], [span, span], color=RULE, lw=1)
    ax.text(0.5, span + 0.12, "All clients", ha="center", va="bottom", fontsize=10, color=MUTED)
    if names:
        ax.plot([x_cl[0] - 0.47, x_cl[-1] + 0.47], [span, span], color=RULE, lw=1)
        ax.text((x_cl[0] + x_cl[-1]) / 2, span + 0.12, "Each client alone",
                ha="center", va="bottom", fontsize=10, color=MUTED)
    ax.text(-1.95, span + 0.75, title, ha="left", va="bottom", fontsize=12, color=INK, weight="bold")

    # row labels
    for y, key in metric_rows:
        if key is not None:
            ax.text(-0.6, y, PRETTY[key], ha="right", va="center", fontsize=10, color=INK)
    for label, ys in group_spans(metric_rows):
        ax.text(-1.95, np.mean(ys), label, ha="left", va="center", fontsize=8.5, color=MUTED,
                linespacing=1.1)

    right = (x_cl[-1] if names else 1.0) + 0.5
    ax.set_xlim(-2.0, right)
    ax.set_ylim(min(y for y, _ in metric_rows) - 0.6, span + 1.4)
    ax.axis("off")
    return right


def group_spans(metric_rows):
    out, cur, label_of = [], [], {k: g for g, keys in GROUPS for k in keys}
    last = None
    for y, key in metric_rows:
        if key is None:
            continue
        g = label_of[key]
        if g != last and cur:
            out.append((last, cur)); cur = []
        cur.append(y); last = g
    if cur:
        out.append((last, cur))
    return out


def main() -> None:
    data = json.loads((EXP / "metrics.json").read_text())
    splits = [s for s in ("by_tissue", "by_platform") if s in data["partitions"]]

    # rows from the top: group 1, a gap, group 2
    rows, y = [], 0.0
    for gi, (_, keys) in enumerate(GROUPS):
        if gi:
            rows.append((y, None)); y -= 0.45
        for k in keys:
            rows.append((y, k)); y -= 1.0
    rows = [(r[0], r[1]) for r in rows]

    n_max = max(len(data["partitions"][s]["clients"]) for s in splits)
    fig_w = 4.2 + 1.05 * (2.5 + n_max)
    fig, axes = plt.subplots(len(splits), 1, figsize=(fig_w, 5.2 * len(splits) + 0.9), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, split in zip(axes[:, 0], splits):
        n = len(data["partitions"][split]["clients"])
        held = data["partitions"][split].get("held_out")
        test = f"  ·  test: {held} (held out)" if held else ""
        panel(ax, data["partitions"][split], rows, f"{TITLES.get(split, split)}  ({n} clients){test}")

    fig.text(0.02, 0.985, "scVI: centralised, federated and single-client training",
             fontsize=15, weight="bold", color=INK, va="top")
    note = ("Scores on the held-out cells, which no model trained on.\nDarker = better for every metric."
            + ("" if data["has_labels"] else "  No cell-type labels: biological metrics n/a."))
    fig.text(0.02, 0.012, note, fontsize=8.5, color=MUTED, va="bottom")

    cax = fig.add_axes([0.70, 0.022, 0.25, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); cb.ax.tick_params(labelsize=8, colors=MUTED)
    cb.outline.set_visible(False)
    cax.set_title("Score (darker = better)", fontsize=8.5, color=MUTED, loc="left")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.93, bottom=0.07, hspace=0.18)

    out = EXP / "plots" / "summary.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
