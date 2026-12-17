"""
Figure 5 (JHM) - Multi-modal vs single-modal GINE, 6 x 5 repeated parent-grouped CV.

Same layout and styling as the original manuscript figure
(figures/Figure_OOF_Multi_vs_Single/figure_oof_multi_vs_single_GINE_Kekule_v4.py):

(a) Parity plot for all 413 species. Each species was held out once in each of the
    six repeats; the plotted prediction is the plain mean of those six held-out
    predictions (no rank or weighted aggregation). Multi-modal = GINE_full
    (graph + 9 descriptors), single-modal = GINE_graph.
(b) Test R^2 of each of the 30 outer folds (6 repeats x 5 parent-grouped folds),
    box plot with the individual folds jittered on top.

Training: epoch budget by early stopping on the inner parent-grouped split
(up to 3000 epochs, patience 300; SWA 50), seeds 17 and 53 averaged.

Data: revisions/parent_grouped/JHM_rerun/architecture_comparison/early_stopping/summary/
    mean_of_six_predictions_es.csv   model, row_id, logk, parent_id, predicted
    fold_metrics_30_es.csv           model, repeat, outer_fold, R2, RMSE, n_test
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "revisions").is_dir())
SUMMARY = (REPO / "revisions" / "parent_grouped" / "JHM_rerun" / "architecture_comparison"
           / "early_stopping" / "summary")
# JHM_TUNED=1: nested-tuned GINE (nested_tuning/results/figure_data)
TUNED = os.environ.get("JHM_TUNED") == "1"
if TUNED:
    SUMMARY = REPO / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/figure_data"
SFX = "_tuned" if TUNED else ""

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

COLORS = {"Multi": "#4C72B0", "Single": "#DD8452"}
LABELS = {"Multi": "Multi-modal", "Single": "Single-modal"}
MODEL = {"Multi": "GINE_full", "Single": "GINE_graph"}
MODS = ["Multi", "Single"]

CM = 1 / 2.54
DPI = 600
LABEL_FS, TICK_FS, ANNOT_FS, PANEL_FS = 9, 8, 7.5, 11
SCATTER_TICKS = [-2, 0, 2, 4, 6, 8, 10]
JITTER_SEED = 42

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf",
           "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})


def _r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def _rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


preds = pd.read_csv(SUMMARY / "mean_of_six_predictions_es.csv")
folds = pd.read_csv(SUMMARY / "fold_metrics_30_es.csv")


def load(mod):
    p = preds[preds.model == MODEL[mod]].sort_values("row_id")
    f = folds[folds.model == MODEL[mod]].sort_values(["repeat", "outer_fold"])
    assert len(p) == 413 and len(f) == 30, (mod, len(p), len(f))
    return {"obs": p["logk"].to_numpy(float), "pred": p["predicted"].to_numpy(float),
            "fold_r2": f["R2"].to_numpy(float), "fold_rmse": f["RMSE"].to_numpy(float)}


D = {m: load(m) for m in MODS}

# common scatter range
allv = np.concatenate([np.r_[D[m]["obs"], D[m]["pred"]] for m in MODS])
pad = (allv.max() - allv.min()) * 0.04
vmin, vmax = allv.min() - pad, allv.max() + pad
vmax += 1.6  # headroom so the R2/RMSE annotation does not cover the phenolates near (9, 9.5)

# --- figure ------------------------------------------------------------------
fig = plt.figure(figsize=(14.5 * CM, 7.2 * CM), dpi=DPI)
gs = gridspec.GridSpec(1, 2, width_ratios=[1.45, 1.0], wspace=0.34,
                       left=0.085, right=0.975, top=0.93, bottom=0.155)

# (a) parity overlay, mean of six held-out predictions per species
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
# annotation = primary metric (30-fold mean +/- SD), identical to panel (b) and the text;
# the points themselves are the mean of six held-out predictions per species
for k, m in enumerate(MODS):
    fr, fe = D[m]["fold_r2"], D[m]["fold_rmse"]
    axa.text(0.035, 0.965 - 0.075 * k,
             f"$R^2$ = {fr.mean():.3f} ± {fr.std(ddof=1):.3f}, "
             f"RMSE = {fe.mean():.2f} ± {fe.std(ddof=1):.2f}",
             transform=axa.transAxes, color=COLORS[m], fontsize=ANNOT_FS,
             va="top", ha="left", fontweight="bold")
axa.legend(fontsize=ANNOT_FS, frameon=False, loc="lower right",
           markerscale=1.3, handletextpad=0.3)

# (b) per-fold test R2 box plot + jittered folds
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
# mean +/- SD of the 30 fold R2 (the primary metric) above each box; white diamond = mean
top = max(d.max() for d in data)
for i, m in enumerate(MODS):
    mu, sd = data[i].mean(), data[i].std(ddof=1)
    axb.scatter([pos[i]], [mu], marker="D", s=16, facecolor="white", edgecolor="black",
                linewidths=0.8, zorder=4)
    axb.text(pos[i], top + 0.012, f"{mu:.3f} ± {sd:.3f}", ha="center", va="bottom",
             fontsize=ANNOT_FS, color=COLORS[m], fontweight="bold")
lo_b = min(d.min() for d in data)
axb.set_ylim(lo_b - 0.02, top + 0.055)
axb.tick_params(labelsize=TICK_FS)
for sp in axb.spines.values():
    sp.set_linewidth(0.6)

for ax, tag in ((axa, "(a)"), (axb, "(b)")):
    ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-34, 6),
                textcoords="offset points", fontsize=PANEL_FS, fontweight="bold",
                va="bottom", ha="left")

png = HERE / f"figure5_multi_vs_single{SFX}.png"
pdf = HERE / f"figure5_multi_vs_single{SFX}.pdf"
fig.savefig(png, dpi=DPI, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)
for m in MODS:
    fr, fe = D[m]["fold_r2"], D[m]["fold_rmse"]
    print(f"{LABELS[m]}: mean-of-six R2={_r2(D[m]['obs'], D[m]['pred']):.3f} "
          f"RMSE={_rmse(D[m]['obs'], D[m]['pred']):.3f} | 30 folds R2 "
          f"mean={fr.mean():.3f} sd={fr.std(ddof=1):.3f} median={np.median(fr):.3f} "
          f"min={fr.min():.3f} max={fr.max():.3f} | RMSE mean={fe.mean():.3f}")
print(f"Saved: {png}")
