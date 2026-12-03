"""
Speciation-resolution check (dataset / leakage defense).

Ionization states are kept as independent species and the CV split is at the
datapoint level. If the model merely memorized the molecular scaffold this would
be near-duplicate leakage; but if it instead resolves the (often large) log k
differences between protonation states of the SAME scaffold, that is direct
evidence it learns speciation-dependent reactivity (formal charge, etc.).

This script pairs out-of-fold (held-out) predictions of species that share a
parent scaffold and plots the predicted vs observed within-parent Δlog k.

Models: GINE ImplicitH Kekule Multi v4 (multi-modal) and Single v4 (single-modal),
overlaid on one plot. Output (paper format, Arial, no title, 10 pt labels/ticks):
  speciation_gap_resolution.png / .pdf
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import re
from itertools import combinations
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = REPO_ROOT
MODELS = {
    "Multi-modal": {
        "path": (RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v4"
                 / "GINE_ImplicitH_Kekule_Multi_v4_Results_Prediction.xlsx"),
        "color": "#4C72B0",
    },
    "Single-modal": {
        "path": (RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Single_v4"
                 / "GINE_ImplicitH_Kekule_Single_v4_Results_Prediction.xlsx"),
        "color": "#DD8452",
    },
}
OUT = Path(__file__).resolve().parent

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf"):
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        break
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# Trailing parenthetical that denotes a protonation/ionization state (not part
# of the compound identity). Only these are stripped to define the parent.
SPECIES_TAG = re.compile(
    r"\s*\(\s*((mono|di|tri)\s*)?"
    r"(anion|cation|protonated|deprotonated|zwitterion|neutral)\s*\)\s*$",
    flags=re.IGNORECASE,
)


def parent_of(name: str) -> str:
    return SPECIES_TAG.sub("", name).strip()


def oof_pairs(pred_path):
    """Out-of-fold within-parent species pairs (dObs, dPred) for one model."""
    df = pd.read_excel(pred_path)
    test = df[df["Dataset"].astype(str).str.lower().str.contains("test")]
    oof = (test.groupby(["SampleIdx", "Compound"], as_index=False)
           .agg(Observed=("Observed", "mean"), Predicted=("Predicted", "mean")))
    oof["Parent"] = oof["Compound"].map(parent_of)
    rows = []
    for parent, g in oof.groupby("Parent"):
        if len(g) < 2:
            continue
        g = g.reset_index(drop=True)
        for i, j in combinations(range(len(g)), 2):
            rows.append({
                "Parent": parent,
                "dObs": g.loc[i, "Observed"] - g.loc[j, "Observed"],
                "dPred": g.loc[i, "Predicted"] - g.loc[j, "Predicted"],
            })
    return pd.DataFrame(rows)


results = {}
for name, cfg in MODELS.items():
    pairs = oof_pairs(cfg["path"])
    r, p = stats.pearsonr(pairs["dObs"], pairs["dPred"])
    slope = np.polyfit(pairs["dObs"], pairs["dPred"], 1)[0]
    sign_ok = (np.sign(pairs["dObs"]) == np.sign(pairs["dPred"])).mean()
    results[name] = {"pairs": pairs, "r": r, "slope": slope, "sign": sign_ok}
    print(f"{name:12s}: parents={pairs['Parent'].nunique()} pairs={len(pairs)} "
          f"r={r:.3f} (p={p:.1e}) slope={slope:.2f} sign={sign_ok*100:.0f}%")

# --- figure -------------------------------------------------------------------
CM = 1 / 2.54
fig, ax = plt.subplots(figsize=(8.8 * CM, 8.8 * CM))

lim = np.ceil(max(res["pairs"][["dObs", "dPred"]].abs().to_numpy().max()
                  for res in results.values()))
ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8, ls="--", zorder=1)
ax.axhline(0, color="grey", lw=0.5, alpha=0.6, zorder=1)
ax.axvline(0, color="grey", lw=0.5, alpha=0.6, zorder=1)

for name, cfg in MODELS.items():
    pr = results[name]["pairs"]
    ax.scatter(pr["dObs"], pr["dPred"], s=22, color=cfg["color"],
               alpha=0.75, edgecolor="white", linewidth=0.3, zorder=3,
               label=f"{name} ($r$ = {results[name]['r']:.2f})")

ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect("equal")
ticks = np.arange(-int(lim), int(lim) + 1)
ticks = ticks[ticks % 2 == 0]          # even ticks, identical on both axes
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_xlabel("Observed $\\Delta$log $k_\\mathrm{O_3}$ (species pair)")
ax.set_ylabel("Predicted $\\Delta$log $k_\\mathrm{O_3}$ (species pair)")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderpad=0.2)
for sp in ax.spines.values():
    sp.set_linewidth(0.8)
ax.tick_params(length=3)

fig.tight_layout(pad=0.3)
fig.savefig(OUT / "speciation_gap_resolution.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "speciation_gap_resolution.pdf", bbox_inches="tight")
print(f"Saved: {OUT / 'speciation_gap_resolution.png'}")
