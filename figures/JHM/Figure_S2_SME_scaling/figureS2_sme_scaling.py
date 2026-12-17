"""JHM Figure S2: maximum SME sensitivity per compound vs observed log kO3 (GINE, multi vs single).

Rewrite of figures/Figure_site_quantification/Figure5_site_quantification.ipynb for the parent-grouped
protocol. For each compound, y = the largest SME value over its cohort-defining functional-group
fragments (each fragment value = mean over the 12 models for which the compound was held out).
Drawing (size, colors, 1:1 line, OLS fits, legend with slopes) is that of the original.

Data:   sme_cohorts/results/sme_fragment_means.csv           (fixed template)
        nested_tuning/results/sme/sme_fragment_means.csv     (JHM_TUNED=1)
Output: figureS2_sme_scaling[_tuned].png / .pdf
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "revisions").is_dir())
RERUN = ROOT / "revisions/parent_grouped/JHM_rerun"
SME = RERUN / "sme_cohorts/results/sme_fragment_means.csv"
SUFFIX = ""
if os.environ.get("JHM_TUNED") == "1":
    SME = RERUN / "nested_tuning/results/sme/sme_fragment_means.csv"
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


def main():
    sme = pd.read_csv(SME)
    mx = sme.groupby("row_id").agg(logk=("logk", "first"),
                                   **{m: (m, "max") for m, _ in MODELS.values()})
    x = mx.logk.to_numpy()
    fit = {}
    for name, (m, _) in MODELS.items():
        r = stats.linregress(x, mx[m])
        fit[name] = r
        print(f"{name:12s} ({m}): n={len(mx)} slope={r.slope:.3f} intercept={r.intercept:+.3f} "
              f"r={r.rvalue:.3f} below 1:1={100 * np.mean(mx[m] < x):.0f}%")

    CM = 1 / 2.54
    vals = np.concatenate([x] + [mx[m].to_numpy() for m, _ in MODELS.values()])
    pad = 0.05 * (vals.max() - vals.min())
    lim = (vals.min() - pad, vals.max() + pad)
    fig, ax = plt.subplots(figsize=(9 * CM, 9 * CM))
    ax.plot(lim, lim, color="grey", lw=0.9, ls="--", zorder=1, label="y = x")
    for name, (m, color) in MODELS.items():
        ax.scatter(x, mx[m], s=9, alpha=0.45, color=color, edgecolor="none", zorder=2,
                   label=f"{name} (slope {fit[name].slope:.2f})")
        xs = np.array(lim)
        ax.plot(xs, fit[name].slope * xs + fit[name].intercept, color=color, lw=1.4, zorder=3)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed log $k_\\mathrm{O_3}$")
    ax.set_ylabel("Max SME sensitivity (log $k_\\mathrm{O_3}$)")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.tick_params(length=3)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figureS2_sme_scaling{SUFFIX}.{ext}", dpi=600, bbox_inches="tight")
    print("Saved:", HERE / f"figureS2_sme_scaling{SUFFIX}.png")


if __name__ == "__main__":
    main()
