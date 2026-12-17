"""JHM Figure S1: within-parent differences in log kO3, predicted vs observed (GINE, multi vs single).

Rewrite of figures/Speciation_resolution/speciation_gap_resolution.py for the parent-grouped protocol:
    - parents are the curated parent_id of the dataset, not a name rule;
    - every pair of species of one parent is used (parents with >= 2 species);
    - the prediction of a species is the mean of its six held-out predictions (one per repetition),
      so both members of a pair are always predicted by models that never saw the parent.
Drawing (size, colors, axes, legend with Pearson r) is that of the original.

Data:   architecture_comparison/early_stopping/summary/mean_of_six_predictions_es.csv (fixed template)
        nested_tuning/results/figure_data/mean_of_six_predictions_es.csv          (JHM_TUNED=1)
Output: figureS1_speciation_pairs[_tuned].png / .pdf and the pair table figureS1_pairs[_tuned].csv
"""
import os
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "revisions").is_dir())
RERUN = ROOT / "revisions/parent_grouped/JHM_rerun"
PRED = RERUN / "architecture_comparison/early_stopping/summary/mean_of_six_predictions_es.csv"
SUFFIX = ""
if os.environ.get("JHM_TUNED") == "1":
    PRED = RERUN / "nested_tuning/results/figure_data/mean_of_six_predictions_es.csv"
    SUFFIX = "_tuned"

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

MODELS = {"Multi-modal": ("GINE_full", "#4C72B0"), "Single-modal": ("GINE_graph", "#DD8452")}

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf"):
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        break
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})


def pairs_of(df):
    rows = []
    for parent, g in df.groupby("parent_id"):
        g = g.sort_values("row_id").reset_index(drop=True)
        for i, j in combinations(range(len(g)), 2):
            rows.append({"parent_id": parent, "row_i": g.row_id[i], "row_j": g.row_id[j],
                         "dObs": g.logk[i] - g.logk[j], "dPred": g.predicted[i] - g.predicted[j]})
    return pd.DataFrame(rows)


def main():
    mos = pd.read_csv(PRED)
    res, tables = {}, []
    for name, (model, _) in MODELS.items():
        pr = pairs_of(mos[mos.model == model])
        r = stats.pearsonr(pr.dObs, pr.dPred)[0]
        slope = np.polyfit(pr.dObs, pr.dPred, 1)[0]
        sign = (np.sign(pr.dObs) == np.sign(pr.dPred)).mean()
        res[name] = (pr, r)
        tables.append(pr.assign(model=model))
        print(f"{name:12s} ({model}): parents={pr.parent_id.nunique()} pairs={len(pr)} r={r:.3f} "
              f"slope={slope:.2f} sign agreement={100 * sign:.0f}%")
    pd.concat(tables).round(4).to_csv(HERE / f"figureS1_pairs{SUFFIX}.csv", index=False)

    CM = 1 / 2.54
    fig, ax = plt.subplots(figsize=(8.8 * CM, 8.8 * CM))
    lim = np.ceil(max(pr[["dObs", "dPred"]].abs().to_numpy().max() for pr, _ in res.values()))
    ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8, ls="--", zorder=1)
    ax.axhline(0, color="grey", lw=0.5, alpha=0.6, zorder=1)
    ax.axvline(0, color="grey", lw=0.5, alpha=0.6, zorder=1)
    for name, (model, color) in MODELS.items():
        pr, r = res[name]
        ax.scatter(pr.dObs, pr.dPred, s=22, color=color, alpha=0.75, edgecolor="white",
                   linewidth=0.3, zorder=3, label=f"{name} ($r$ = {r:.2f})")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ticks = np.arange(-int(lim), int(lim) + 1)
    ticks = ticks[ticks % 2 == 0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Observed $\\Delta$log $k_\\mathrm{O_3}$ (species pair)")
    ax.set_ylabel("Predicted $\\Delta$log $k_\\mathrm{O_3}$ (species pair)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderpad=0.2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.tick_params(length=3)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figureS1_speciation_pairs{SUFFIX}.{ext}", dpi=600, bbox_inches="tight")
    print("Saved:", HERE / f"figureS1_speciation_pairs{SUFFIX}.png")


if __name__ == "__main__":
    main()
