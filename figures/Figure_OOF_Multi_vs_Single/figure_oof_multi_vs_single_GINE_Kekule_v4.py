"""
GINE / ImplicitH / Kekule / v4 — Multi-modal vs Single-modal prediction performance.

(a) Out-of-fold (WeightedOOF6Repeat) ensemble parity plot for all 432 species,
    Multi-modal (blue) and Single-modal (orange) overlaid.
(b) Per-fold (30-fold nested CV) Test R^2 distribution as a boxplot, Multi-modal
    vs Single-modal, with the individual folds overlaid as jittered points.

Data (per modality):
  results_*/<Model>_Results_Summary.xlsx            -> Test_R2 per fold
  results_*_FGs/CrossValidation_Ensemble_Predictions.xlsx
                                                    -> Observed, WeightedOOF6Repeat_Pred
"""
# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

BENCH = str(RESULTS_ROOT)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

COLORS = {"Multi": "#4C72B0", "Single": "#DD8452"}
LABELS = {"Multi": "Multi-modal", "Single": "Single-modal"}
MODS = ["Multi", "Single"]

CM = 1 / 2.54
DPI = 600
LABEL_FS, TICK_FS, ANNOT_FS, PANEL_FS = 9, 8, 7.5, 11
SCATTER_TICKS = [-2, 0, 2, 4, 6, 8, 10]
JITTER_SEED = 42

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf"):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        break
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})


def _r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def _rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def load(mod):
    rd = os.path.join(BENCH,
                      f"results_GINE_ImplicitH_Kekule_{mod}_v4")
    summ = pd.read_excel(os.path.join(rd, f"GINE_ImplicitH_Kekule_{mod}_v4_Results_Summary.xlsx"))
    ens = pd.read_excel(os.path.join(rd + "_FGs", "CrossValidation_Ensemble_Predictions.xlsx"),
                        sheet_name="SamplePredictions")
    return {
        "obs": ens["Observed"].to_numpy(float),
        "pred": ens["WeightedOOF6Repeat_Pred"].to_numpy(float),
        "fold_r2": summ["Test_R2"].to_numpy(float),
    }


D = {m: load(m) for m in MODS}

# common scatter range
allv = np.concatenate([np.r_[D[m]["obs"], D[m]["pred"]] for m in MODS])
pad = (allv.max() - allv.min()) * 0.04
vmin, vmax = allv.min() - pad, allv.max() + pad

# --- figure ------------------------------------------------------------------
fig = plt.figure(figsize=(14.5 * CM, 7.2 * CM), dpi=DPI)
gs = gridspec.GridSpec(1, 2, width_ratios=[1.45, 1.0], wspace=0.34,
                       left=0.085, right=0.975, top=0.93, bottom=0.155)

# (a) OOF parity overlay
axa = fig.add_subplot(gs[0])
axa.plot([vmin, vmax], [vmin, vmax], "k--", lw=0.8, zorder=0)
for m in MODS:
    axa.scatter(D[m]["obs"], D[m]["pred"], s=11, alpha=0.55, color=COLORS[m],
                linewidths=0, label=LABELS[m], zorder=3)
axa.set_xlim(vmin, vmax); axa.set_ylim(vmin, vmax)
axa.set_xticks(SCATTER_TICKS); axa.set_yticks(SCATTER_TICKS)
axa.set_xlabel("Observed log $k_\\mathrm{O_3}$", fontsize=LABEL_FS)
axa.set_ylabel("Predicted log $k_\\mathrm{O_3}$", fontsize=LABEL_FS)
axa.tick_params(labelsize=TICK_FS)
for sp in axa.spines.values():
    sp.set_linewidth(0.6)
# per-modality R2 / RMSE annotation (colored)
for k, m in enumerate(MODS):
    r2, rm = _r2(D[m]["obs"], D[m]["pred"]), _rmse(D[m]["obs"], D[m]["pred"])
    axa.text(0.035, 0.965 - 0.075 * k,
             f"{LABELS[m]}: $R^2$ = {r2:.3f}, RMSE = {rm:.3f}",
             transform=axa.transAxes, color=COLORS[m], fontsize=ANNOT_FS,
             va="top", ha="left", fontweight="bold")
axa.legend(fontsize=ANNOT_FS, frameon=False, loc="lower right",
           markerscale=1.3, handletextpad=0.3)

# (b) per-fold Test R2 boxplot + jittered folds
axb = fig.add_subplot(gs[1])
pos = [1, 2]
data = [D[m]["fold_r2"] for m in MODS]
bp = axb.boxplot(data, positions=pos, widths=0.55, showfliers=False,
                 patch_artist=True, zorder=2,
                 medianprops=dict(color="black", linewidth=1.3),
                 whiskerprops=dict(color="#333333", linewidth=0.9),
                 capprops=dict(color="#333333", linewidth=0.9))
for patch, m in zip(bp["boxes"], MODS):
    patch.set_facecolor(COLORS[m]); patch.set_alpha(0.35)
    patch.set_edgecolor(COLORS[m]); patch.set_linewidth(1.0)
rng = np.random.default_rng(JITTER_SEED)
for i, m in enumerate(MODS):
    xj = pos[i] + rng.uniform(-0.15, 0.15, size=len(data[i]))
    axb.scatter(xj, data[i], s=13, color=COLORS[m], alpha=0.5, linewidths=0, zorder=3)
axb.set_xticks(pos)
axb.set_xticklabels([LABELS[m] for m in MODS], fontsize=LABEL_FS)
axb.set_ylabel("Test $R^2$ (per fold, 30-fold CV)", fontsize=LABEL_FS)
axb.set_xlim(0.4, 2.6)
axb.tick_params(labelsize=TICK_FS)
for sp in axb.spines.values():
    sp.set_linewidth(0.6)

for ax, tag in ((axa, "(a)"), (axb, "(b)")):
    ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-34, 6),
                textcoords="offset points", fontsize=PANEL_FS, fontweight="bold",
                va="bottom", ha="left")

png = os.path.join(OUT_DIR, "figure_oof_multi_vs_single_GINE_Kekule_v4.png")
pdf = os.path.join(OUT_DIR, "figure_oof_multi_vs_single_GINE_Kekule_v4.pdf")
fig.savefig(png, dpi=DPI, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)
for m in MODS:
    fr = D[m]["fold_r2"]
    print(f"{LABELS[m]}: OOF R2={_r2(D[m]['obs'],D[m]['pred']):.3f} "
          f"RMSE={_rmse(D[m]['obs'],D[m]['pred']):.3f} | "
          f"fold Test R2 median={np.median(fr):.3f} mean={fr.mean():.3f}")
print(f"Saved: {png}")
print(f"Saved: {pdf}")
