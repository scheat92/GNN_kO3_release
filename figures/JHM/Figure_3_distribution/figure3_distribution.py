"""
JHM Figure 3 — dataset chemical space & target (413 records, 335 parents).

Same layout and styling as figures/Dataset_chemical_space/chemical_space_logk_distribution.py
(the Water Research version); only the data source changed.
(a) Horizontal histogram of log k(O3) (0.5 bins) with a Gaussian KDE (Scott).
(b) Per-cohort violin + jittered records + narrow box (white median), cohorts ordered by
    descending median, n above each violin.
Data: revisions/parent_grouped/JHM_rerun/rerun_413/results/cohort_distribution.csv
Output: figure3_distribution.png / .pdf (this folder)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from scipy.stats import gaussian_kde

OUT = Path(__file__).resolve().parent
REPO = next(p for p in OUT.parents if (p / "revisions").is_dir())
DATA = REPO / "revisions/parent_grouped/JHM_rerun/rerun_413/results/cohort_distribution.csv"

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf",
           "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"):
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

full = pd.read_csv(DATA)
full["Cohort"] = full["cohort"]
COHORT_DISPLAY = {
    "Phenol/Phenoxide": "Phenol/phenoxide",
    "Arylamine": "Arylamine",
    "Alkylamine": "Alkylamine",
    "Aliphatic S": "Aliphatic S",
    "Alkene": "Alkene",
    "Heteroaromatic": "Heteroaromatics",
    "Aryl Ether": "Aryl ether",
    "Others": "Others",
}
unknown = set(full["Cohort"]) - set(COHORT_DISPLAY)
assert not unknown, f"unmapped cohorts: {unknown}"

stat = (full.groupby("Cohort")["logk"].agg(n="size", med="median")
        .reindex([c for c in COHORT_DISPLAY]).reset_index())
order = (full.groupby("Cohort")["logk"].median()
         .reindex([c for c in COHORT_DISPLAY]).dropna()
         .sort_values(ascending=False).index.tolist())
data = [full.loc[full["Cohort"] == c, "logk"].values for c in order]

VIOLIN_COLOR = "#1f77b4"
lo, hi = np.floor(full["logk"].min()), np.ceil(full["logk"].max())
ylo = lo - 0.5  # axis floor below the lowest record (-2.00) so whiskers do not touch the frame
rng = np.random.default_rng(0)

CM = 1 / 2.54
fig = plt.figure(figsize=(18.0 * CM, 8.4 * CM))
gs = gridspec.GridSpec(1, 2, width_ratios=[0.8, 2.0], wspace=0.05,
                       left=0.075, right=0.985, top=0.96, bottom=0.215)

# (a) histogram + KDE
ax = fig.add_subplot(gs[0, 0])
bins = np.arange(lo, hi + 0.5, 0.5)
ax.hist(full["logk"], bins=bins, orientation="horizontal",
        color="#4C72B0", edgecolor="white", linewidth=0.4)
yk = np.linspace(ylo, hi, 300)
xk = gaussian_kde(full["logk"].values)(yk) * len(full) * 0.5
ax.plot(xk, yk, color="#22406E", lw=1.5, alpha=0.9)
ax.set_xlabel("Number of species")
ax.set_ylabel("log $k_\\mathrm{O_3}$ (M$^{-1}$ s$^{-1}$)")
ax.set_ylim(ylo, hi)
ax.set_xticks([0, 10, 20, 30, 40])
ax.annotate("(a)", xy=(0, 1), xycoords="axes fraction", xytext=(-30, 6),
            textcoords="offset points", fontsize=11, fontweight="bold",
            va="bottom", ha="left")
# placed at the right so it does not overlap the top histogram bar
ax.text(0.96, 0.99, f"$n$ = {len(full)} species", transform=ax.transAxes,
        va="top", ha="right", fontsize=9)
ax.tick_params(length=3)
for s in ax.spines.values():
    s.set_linewidth(0.8)

# (b) per-cohort violins
axb = fig.add_subplot(gs[0, 1], sharey=ax)
pos = np.arange(1, len(order) + 1)
vp = axb.violinplot(data, positions=pos, widths=0.82,
                    showmeans=False, showmedians=False, showextrema=False)
for body in vp["bodies"]:
    body.set_facecolor(VIOLIN_COLOR)
    body.set_alpha(0.25)
    body.set_edgecolor("none")
    body.set_linewidth(0)
for i, vals in enumerate(data):
    xj = pos[i] + rng.uniform(-0.13, 0.13, size=len(vals))
    axb.scatter(xj, vals, s=7, color=VIOLIN_COLOR, alpha=0.5, linewidths=0, zorder=2)
    axb.text(pos[i], hi + 0.02 * (hi - lo), f"n={len(vals)}",
             ha="center", va="bottom", fontsize=7, color="#444444")
axb.boxplot(data, positions=pos, widths=0.12, showfliers=False, showcaps=False,
            patch_artist=True, zorder=4,
            medianprops=dict(color="white", linewidth=1.2),
            boxprops=dict(facecolor="black", edgecolor="black", linewidth=0.8),
            whiskerprops=dict(color="black", linewidth=1.0))
axb.set_xticks(pos)
axb.set_xticklabels([COHORT_DISPLAY[c] for c in order], rotation=45, ha="right")
axb.set_xlim(0.4, len(order) + 0.6)
axb.tick_params(length=3)
plt.setp(axb.get_yticklabels(), visible=False)
axb.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(-6, 6),
             textcoords="offset points", fontsize=11, fontweight="bold",
             va="bottom", ha="left")
for s in axb.spines.values():
    s.set_linewidth(0.8)

fig.savefig(OUT / "figure3_distribution.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "figure3_distribution.pdf", bbox_inches="tight")
print("cohort stats:\n", stat.to_string(index=False))
print(f"records={len(full)}  range={full.logk.min():.2f}..{full.logk.max():.2f}")
