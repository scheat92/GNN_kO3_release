"""
Figure 6 (JHM) - cohort-level substructure masking (SME), held-out models only.

Same layout and styling as the original manuscript figure
(figures/Figure_SME_comparisons/Figure4_combined_ab_SME_violin.py): two stacked panels sharing the
cohort axis, split violins (Gaussian KDE, Scott bandwidth, cut at the data range, equal maximum width)
with an inner box (Q1-Q3, white median, whiskers to 1.5 IQR, white diamond = mean), "All" pools every fragment, alkene
column highlighted. seaborn is not used; the violins are drawn directly with the same settings.

(a) Multi-modal GINE (blue) vs single-modal GINE (orange)
(b) Multi-modal GINE, full (blue) vs C=C-count descriptor removed (green)
(c) Paired differences per fragment, full multi-modal minus each reference model: mean with the 95%
    parent-cluster bootstrap CI (sme_cohort_contrasts.csv). Orange = minus single-modal (panel a),
    green = minus C=C-count-removed (panel b). Draft variant with a third panel.

One value = one functional-group instance of a cohort-defining group, averaged over the 12 models
for which its species was held out (6 repeats x 2 seeds, early-stopping budget).

Data: revisions/parent_grouped/JHM_rerun/sme_cohorts/results/sme_fragment_means.csv
Output: figure6_sme_cohorts_abc.png / .pdf (this folder)
usage: python figure6_sme_cohorts_abc.py [path/to/sme_fragment_means.csv]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "revisions").is_dir())
DATA = (Path(sys.argv[1]) if len(sys.argv) > 1 else
        REPO / "revisions/parent_grouped/JHM_rerun/sme_cohorts/results/sme_fragment_means.csv")
# JHM_TUNED=1: SME of the nested-tuned GINE models (nested_tuning/results/sme)
TUNED = os.environ.get("JHM_TUNED") == "1"
if TUNED and len(sys.argv) == 1:
    DATA = REPO / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/sme/sme_fragment_means.csv"
SFX = "_tuned" if TUNED else ""

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf",
           "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

COHORT_ORDER = ["Phenol/Phenoxide", "Arylamine", "Heteroaromatic", "Alkene",
                "Aliphatic S", "Aryl Ether", "Alkylamine"]
PLOT_ORDER = ["All"] + COHORT_ORDER
DISPLAY = {
    "All": "All", "Phenol/Phenoxide": "Phenol/\nphenoxide", "Arylamine": "Arylamine",
    "Heteroaromatic": "Hetero-\naromatic", "Alkene": "Alkene", "Aliphatic S": "Aliphatic\nS",
    "Aryl Ether": "Aryl\nether", "Alkylamine": "Alkylamine",
}
HALF_WIDTH = 0.4          # seaborn default width 0.8, split into two halves
EDGE = "#444444"

wide = pd.read_csv(DATA)
CONTRASTS = pd.read_csv(DATA.with_name("sme_cohort_contrasts.csv"))
long = pd.concat([wide.assign(cohort="All"), wide], ignore_index=True)


def half_violin(ax, x, vals, side, color):
    lo, hi = vals.min(), vals.max()
    grid = np.linspace(lo, hi, 256)
    dens = gaussian_kde(vals, bw_method="scott")(grid) if np.ptp(vals) > 0 else np.ones_like(grid)
    w = HALF_WIDTH * dens / dens.max()
    xs = x - w if side == "left" else x + w
    poly_x = np.r_[np.full(len(grid), x), xs[::-1]]
    poly_y = np.r_[grid, grid[::-1]]
    ax.fill(poly_x, poly_y, facecolor=color, edgecolor=EDGE, lw=0.8, zorder=2)


def inner_box(ax, x, vals, color, w=0.075):
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    lo = vals[vals >= q1 - 1.5 * iqr].min()
    hi = vals[vals <= q3 + 1.5 * iqr].max()
    ax.plot([x, x], [lo, hi], color=color, lw=0.8, zorder=4, solid_capstyle="butt")
    ax.add_patch(Rectangle((x - w / 2, q1), w, iqr, facecolor=color, edgecolor=color, lw=0.5, zorder=5))
    ax.plot([x - w / 2, x + w / 2], [med, med], color="white", lw=1.0, zorder=6)
    # mean of the fragments (the statistic quoted in the text): white diamond, as in Fig. 5b
    ax.scatter([x], [vals.mean()], marker="D", s=14, facecolor="white", edgecolor="black",
               linewidths=0.7, zorder=7)


def draw_panel(ax, cols, palette, box_dark, labels, panel, ylim, show_xticklabels):
    ai = PLOT_ORDER.index("Alkene")
    ax.axvspan(ai - 0.5, ai + 0.5, color="#FFF3CC", zorder=0)
    ax.axhline(0, color="grey", lw=0.8, zorder=1)
    ax.axvline(0.5, color="grey", lw=0.9, zorder=1)
    for i, coh in enumerate(PLOT_ORDER):
        d = long[long.cohort == coh]
        for col, side, xoff in zip(cols, ("left", "right"), (-0.11, 0.11)):
            vals = d[col].to_numpy(float)
            half_violin(ax, i, vals, side, palette[col])
            inner_box(ax, i + xoff, vals, box_dark[col])
    ax.set_xticks(range(len(PLOT_ORDER)))
    ax.set_xticklabels([DISPLAY[c] for c in PLOT_ORDER] if show_xticklabels else [])
    ax.set_ylabel("SME site attribution (log $k_\\mathrm{O_3}$)")
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, len(PLOT_ORDER) - 0.5)
    handles = [Rectangle((0, 0), 1, 1, facecolor=palette[c], edgecolor=EDGE, lw=0.8) for c in cols]
    handles.append(Line2D([], [], ls="none", marker="D", ms=4, mfc="white", mec="black", mew=0.7))
    ax.legend(handles, list(labels) + ["Mean"], frameon=False, loc="upper right", handlelength=1.2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.tick_params(length=3)
    ax.text(-0.075, 1.0, panel, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="top", ha="right")


values = wide[["GINE_full", "GINE_graph", "GINE_no_CC"]].to_numpy()
ylim = (np.floor(values.min()) - 0.5, np.ceil(values.max()) + 1.5)   # headroom for the legend

def paired_panel(ax, panel):
    """Full multi-modal minus reference, per cohort: mean and 95% parent-cluster bootstrap CI."""
    ai = PLOT_ORDER.index("Alkene")
    ax.axvspan(ai - 0.5, ai + 0.5, color="#FFF3CC", zorder=0)
    ax.axhline(0, color="grey", lw=0.8, zorder=1)
    ax.axvline(0.5, color="grey", lw=0.9, zorder=1)
    c = CONTRASTS.set_index(["cohort", "a", "b"])
    specs = [  # (row in contrasts, sign so that the value is full minus reference, colour, label, offset)
        (("GINE_full", "GINE_graph"), 1, "#DD8452", "Full multi-modal − single-modal", -0.11),
        (("GINE_no_CC", "GINE_full"), -1, "#55A868", "Full multi-modal − C=C count removed", 0.11),
    ]
    lows = []
    for (a, b), sign, color, label, xoff in specs:
        rows = [c.loc[(coh, a, b)] for coh in PLOT_ORDER]
        mean = np.array([sign * r.mean_difference for r in rows])
        lo = np.array([min(sign * r.ci95_low, sign * r.ci95_high) for r in rows])
        hi = np.array([max(sign * r.ci95_low, sign * r.ci95_high) for r in rows])
        lows.append(lo.min())
        ax.errorbar(np.arange(len(PLOT_ORDER)) + xoff, mean, yerr=[mean - lo, hi - mean], fmt="o",
                    color=color, markersize=5, markeredgecolor="black", markeredgewidth=0.5,
                    elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3, label=label)
    ax.set_xticks(range(len(PLOT_ORDER)))
    ax.set_xticklabels([DISPLAY[k] for k in PLOT_ORDER])
    ax.set_xlim(-0.5, len(PLOT_ORDER) - 0.5)
    # lower limit follows the data (CI ends plus room for the legend); -1.1 for the fixed-template data
    ax.set_ylim(min(-1.1, np.floor((min(lows) - 0.35) * 10) / 10), 0.5)
    ax.set_ylabel("ΔSME (log $k_\\mathrm{O_3}$)")
    ax.legend(frameon=False, loc="lower right", handlelength=1.0, numpoints=1)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.tick_params(length=3)
    ax.text(-0.075, 1.0, panel, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="top", ha="right")


CM = 1 / 2.54
fig, (axa, axb, axc) = plt.subplots(3, 1, figsize=(19 * CM, 21 * CM), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 1, 0.55]})
draw_panel(axa, ["GINE_full", "GINE_graph"],
           {"GINE_full": "#4C72B0", "GINE_graph": "#DD8452"},
           {"GINE_full": "#1A2E5A", "GINE_graph": "#5A2D0C"},
           ["Multi-modal", "Single-modal"], "(a)", ylim, False)
draw_panel(axb, ["GINE_full", "GINE_no_CC"],
           {"GINE_full": "#4C72B0", "GINE_no_CC": "#55A868"},
           {"GINE_full": "#1A2E5A", "GINE_no_CC": "#1E4D2B"},
           ["Multi-modal (full)", "Multi-modal (C=C count removed)"], "(b)", ylim, False)
paired_panel(axc, "(c)")
fig.subplots_adjust(left=0.085, right=0.985, top=0.985, bottom=0.07, hspace=0.08)
fig.align_ylabels([axa, axb, axc])
fig.savefig(HERE / f"figure6_sme_cohorts_abc{SFX}.png", dpi=600, bbox_inches="tight")
fig.savefig(HERE / f"figure6_sme_cohorts_abc{SFX}.pdf", bbox_inches="tight")
n = wide.groupby("cohort").size()
print(f"{len(wide)} fragments; per cohort: " + ", ".join(f"{c} {n.get(c, 0)}" for c in COHORT_ORDER))
print("Saved:", HERE / f"figure6_sme_cohorts_abc{SFX}.png")
