"""
Dataset chemical space & target (Section 3.1).

(a) Horizontal histogram of the modelling target log k(O3) over all 432 species
    (x = number of species, y = log k(O3)).
(b) Per-cohort distribution of log k(O3): one violin per cohort with the
    individual species overlaid as jittered points (alpha 0.5), cohorts ordered
    by descending median reactivity.

Data:
  data/FullDataset_ready_v4.xlsx           (Compound, logk, SMILES)
  cohort labels (FG_class) from the Multi v5 SHAP workbook, aligned by row order
  (FullDataset row i == SampleIdx i; verified logk == Observed).

Paper format: Arial, no title, 10 pt axis labels/ticks.
Output: chemical_space_logk_distribution.png / .pdf
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from scipy.stats import gaussian_kde

ROOT = REPO_ROOT
FULL = FULLDATASET_V4_XLSX
SHAP = (RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v5" / "shap_results"
        / "shap_values_oof_GINE_ImplicitH_Kekule_Multi_v5.xlsx")
OUT = Path(__file__).resolve().parent

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf"):
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        break
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# --- load + align cohort labels by row order ---------------------------------
full = pd.read_excel(FULL)
tab = (pd.read_excel(SHAP, sheet_name="Tabular_SHAP")[["SampleIdx", "FG_class", "Observed"]]
       .sort_values("SampleIdx").reset_index(drop=True))
assert np.allclose(full["logk"].values, tab["Observed"].values, atol=1e-6), "row misalignment"
full["FG_class"] = tab["FG_class"].values

# fold the single Phenol+Arylamine dual-FG compound into Others (footnote)
full["Cohort"] = full["FG_class"].replace({"Phenol + Arylamine": "Others"})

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
stat = (full.groupby("Cohort")["logk"].agg(n="size", med="median")
        .reindex([c for c in COHORT_DISPLAY]).reset_index())

# cohorts ordered by descending median reactivity (drop any empty)
order = (full.groupby("Cohort")["logk"].median()
         .reindex([c for c in COHORT_DISPLAY]).dropna()
         .sort_values(ascending=False).index.tolist())
data = [full.loc[full["Cohort"] == c, "logk"].values for c in order]
VIOLIN_COLOR = "#1f77b4"  # unified (Phenol/phenoxide blue)

lo, hi = np.floor(full["logk"].min()), np.ceil(full["logk"].max())
med = full["logk"].median()
rng = np.random.default_rng(0)  # reproducible jitter

# --- figure ------------------------------------------------------------------
CM = 1 / 2.54
fig = plt.figure(figsize=(18.0 * CM, 8.4 * CM))
gs = gridspec.GridSpec(1, 2, width_ratios=[0.8, 2.0], wspace=0.05,
                       left=0.075, right=0.985, top=0.96, bottom=0.215)

# (a) horizontal histogram: x = count, y = log k(O3)
ax = fig.add_subplot(gs[0, 0])
bins = np.arange(lo, hi + 0.5, 0.5)
ax.hist(full["logk"], bins=bins, orientation="horizontal",
        color="#4C72B0", edgecolor="white", linewidth=0.4)
# smooth density trend (KDE) scaled to the count axis (bin width = 0.5)
yk = np.linspace(lo, hi, 300)
xk = gaussian_kde(full["logk"].values)(yk) * len(full) * 0.5
ax.plot(xk, yk, color="#22406E", lw=1.5, alpha=0.9)
ax.set_xlabel("Number of species")
ax.set_ylabel("log $k_\\mathrm{O_3}$ (M$^{-1}$ s$^{-1}$)")
ax.set_ylim(lo, hi)
ax.set_xticks([0, 10, 20, 30, 40])
ax.annotate("(a)", xy=(0, 1), xycoords="axes fraction", xytext=(-30, 6),
            textcoords="offset points", fontsize=11, fontweight="bold",
            va="bottom", ha="left")
ax.text(0.04, 0.99, f"$n$ = {len(full)} species", transform=ax.transAxes,
        va="top", ha="left", fontsize=9)
ax.tick_params(length=3)
for s in ax.spines.values():
    s.set_linewidth(0.8)

# (b) per-cohort violins + jittered points, shared y scale with (a)
axb = fig.add_subplot(gs[0, 1], sharey=ax)
pos = np.arange(1, len(order) + 1)
vp = axb.violinplot(data, positions=pos, widths=0.82,
                    showmeans=False, showmedians=False, showextrema=False)
for body in vp["bodies"]:
    body.set_facecolor(VIOLIN_COLOR)
    body.set_alpha(0.25)
    body.set_edgecolor("none")
    body.set_linewidth(0)
# jittered individual species (under the box)
for i, vals in enumerate(data):
    xj = pos[i] + rng.uniform(-0.13, 0.13, size=len(vals))
    axb.scatter(xj, vals, s=7, color=VIOLIN_COLOR, alpha=0.5, linewidths=0, zorder=2)
    axb.text(pos[i], hi + 0.02 * (hi - lo), f"n={len(vals)}",
             ha="center", va="bottom", fontsize=7, color="#444444")
# standard internal boxplot: black box, white median (classic violin inner box)
axb.boxplot(data, positions=pos, widths=0.12, showfliers=False, showcaps=False,
            patch_artist=True, zorder=4,
            medianprops=dict(color="white", linewidth=1.2),
            boxprops=dict(facecolor="black", edgecolor="black", linewidth=0.8),
            whiskerprops=dict(color="black", linewidth=1.0))
axb.set_xticks(pos)
axb.set_xticklabels([COHORT_DISPLAY[c] for c in order], rotation=45, ha="right")
axb.set_xlim(0.4, len(order) + 0.6)
axb.tick_params(length=3)
plt.setp(axb.get_yticklabels(), visible=False)  # shared y with (a)
axb.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(-6, 6),
             textcoords="offset points", fontsize=11, fontweight="bold",
             va="bottom", ha="left")
for s in axb.spines.values():
    s.set_linewidth(0.8)

fig.savefig(OUT / "chemical_space_logk_distribution.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "chemical_space_logk_distribution.pdf", bbox_inches="tight")
print("cohort stats:\n", stat.to_string(index=False))
print("Saved: chemical_space_logk_distribution.png / .pdf")
