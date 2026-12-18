import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import EXP, FED  # noqa: E402

EXP_ROOT      = EXP

COLOR_SCVI   = "steelblue"
COLOR_SCANVI = "darkorange"

SPLITS = ["by_tissue", "by_platform"]   # the two partitions, not CV folds

#: how each partition is described in the figure, so the labels say what was
#: actually run instead of inheriting the reference dataset's wording
def _n_clients(split):
    return len(list((FED / split).glob("data_client_*")))


SPLIT_LABELS = {
    "by_tissue":   f"by tissue ({_n_clients('by_tissue')} clients, one artery each)",
    "by_platform": f"by platform ({_n_clients('by_platform')} clients, one technology each)",
}

# ── helpers ───────────────────────────────────────────────────────────────────

def load_val(path):
    try:
        with open(path) as f:
            h = json.load(f)
        return h["elbo_validation"]
    except (FileNotFoundError, KeyError):
        return None


def last10_mean(val):
    return float(np.mean(val[-10:]))


# ── figure ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# One column per strategy that actually ran: run_all.sh defaults to FedAvg only,
# and a figure with two empty columns would read as two failed runs.
ALL_STRATEGIES = [("fedavg", "FedAvg"), ("fedprox", "FedProx"), ("fedadam", "FedAdam")]
def _ran(pattern: str) -> bool:
    """True if some run directory matching *pattern* has a history file.

    any() over the glob generators themselves would always be True — a generator
    is truthy whether or not it yields — so look for an actual first match.
    """
    return any(next((EXP_ROOT / sp).glob(pattern), None) is not None for sp in SPLITS)


STRATEGIES = [(k, t) for k, t in ALL_STRATEGIES
              if _ran(f"*_{k}_*/logs/*history.json")] or ALL_STRATEGIES[:1]

# one row per model that ran: without level_1 there is no scANVI
MODELS = [(m, c, lab) for m, c, lab in (("scvi", COLOR_SCVI, "scVI"), ("scanvi", COLOR_SCANVI, "scANVI"))
          if _ran(f"{m}_fed*/logs/*history.json")] or [("scvi", COLOR_SCVI, "scVI")]

_HEAD_IN, _FOOT_IN = 1.25, 1.05   # inches for title + subtitle + column titles, and x label + legend
fig, axes = plt.subplots(len(MODELS), len(STRATEGIES),
                         # the panels, plus fixed room for the title above and the
                         # legend below, so one panel lays out as well as six
                         figsize=(max(5.2 * len(STRATEGIES) + 1.5, 9.0),
                                  3.6 * len(MODELS) + _HEAD_IN + _FOOT_IN),
                         sharey="row", squeeze=False)

panels = [
    # (row, col, color, model, strategy, fed_hist, centr_hist)
    (row, col, color, model, strategy, f"fed_{model}_history.json", f"centr_{model}_history.json")
    for row, (model, color, _) in enumerate(MODELS)
    for col, (strategy, _) in enumerate(STRATEGIES)
]

for row, col, color, model, strategy, fed_hist, centr_hist in panels:
    ax  = axes[row, col]
    # --mode pretuned writes *_pretuned, --mode tuning writes *_tuning; take
    # whichever this dataset actually has, so the figure works either way.
    tag = next((t for t in (f"{model}_{strategy}_pretuned", f"{model}_{strategy}_tuning")
                if any((EXP_ROOT / sp / t).is_dir() for sp in SPLITS)),
               f"{model}_{strategy}_tuning")

    val_curves   = []
    centr_levels = []

    for split in SPLITS:
        exp_root = EXP_ROOT / split

        val = load_val(exp_root / tag / "logs" / fed_hist)
        if val is not None:
            val_curves.append(val)

        # The level written with the federated server's own function (-get_elbo per
        # cell); scvi's history elbo_validation is on another scale (~1.9x here)
        # and must not be drawn against the federated curves.
        level_file = exp_root / f"{model}_centralized" / "logs" / f"centr_{model}_valid_elbo.json"
        if level_file.exists():
            centr_levels.append(json.load(open(level_file))["valid_elbo"])
        else:
            centr_val = load_val(exp_root / f"{model}_centralized" / "logs" / centr_hist)
            if centr_val is not None:
                print(f"[WARN] {exp_root.name}/{model}: centralised level from scvi history, "
                      "not comparable with the federated curves")
                centr_levels.append(last10_mean(centr_val))

    if val_curves:
        alphas = np.linspace(0.3, 1.0, len(val_curves))
        for val, alpha in zip(val_curves, alphas):
            ax.plot(val, color=color, linewidth=1.5, alpha=alpha)

    else:
        ax.text(0.5, 0.5, "not available yet", ha="center", va="center",
                fontsize=10, color="gray", transform=ax.transAxes)

    if centr_levels:
        cm, cs = np.mean(centr_levels), np.std(centr_levels)
        ax.axhline(cm, color=color, linestyle=":", linewidth=1.8)
        ax.axhspan(cm - cs, cm + cs, color=color, alpha=0.08)

    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.set_xlabel("Round" if row == len(MODELS) - 1 else "")
    if col == 0:
        ax.set_ylabel("Loss")

# column titles
for ax, title in zip(axes[0], [t for _, t in STRATEGIES]):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=6)

# row labels
for ax, label, color in zip(axes[:, 0],
                             [lab for _, _, lab in MODELS],
                             [c for _, c, _ in MODELS]):
    ax.annotate(
        label, xy=(-0.15, 0.5), xycoords="axes fraction",
        ha="right", va="center", rotation=90,
        fontsize=12, fontweight="bold", color=color,
    )

# In the model's own colour when there is only one model; neutral when the rows
# use different colours and the legend has to speak for all of them.
LEGEND_COLOR = MODELS[0][1] if len(MODELS) == 1 else "black"
legend_elements = [
    Line2D([0], [0], color=LEGEND_COLOR, linewidth=1.5, alpha=0.3,
           label=f"{SPLITS[0]}  (lightest)"),
    Line2D([0], [0], color=LEGEND_COLOR, linewidth=1.5, alpha=1.0,
           label=f"{SPLITS[-1]}  (darkest)"),
    Line2D([0], [0], color="none",  linewidth=0,   label=""),
    Line2D([0], [0], color=LEGEND_COLOR, linewidth=1.8, linestyle=":",
           label=r"$\it{Centralised\ baseline\ (val,\ mean \pm std)}$"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=2, fontsize=10,
           bbox_to_anchor=(0.5, 0.0), frameon=False)

H = fig.get_figheight()
fig.subplots_adjust(left=0.13, right=0.97, top=1 - _HEAD_IN / H, bottom=_FOOT_IN / H,
                    hspace=0.35, wspace=0.12)
fig.suptitle(f"Federated {' / '.join(lab for _, _, lab in MODELS)} — validation loss, one line per partition",
             fontsize=14, fontweight="bold", y=1 - 0.18 / H, va="top")
fig.text(0.5, 1 - 0.55 / H, " · ".join(SPLIT_LABELS[sp] for sp in SPLITS),
         ha="center", va="top", fontsize=10, color="dimgray")

save_path = EXP_ROOT / "plots" / "losses.png"
save_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"[INFO] Saved {save_path}")
