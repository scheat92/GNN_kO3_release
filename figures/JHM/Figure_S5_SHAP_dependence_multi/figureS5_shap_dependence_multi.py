"""
JHM revision copy of explain/GINE_ImplicitH_Kekule_Multi_v4/shap_dependence_arrows_GINE_ImplicitH_Kekule_Multi_v4.py: data = held-out GradientSHAP of GINE_full
(revisions/parent_grouped/JHM_rerun/shap_cohorts); only paths changed.

SHAP dependence panels for the directional (▲/▼) cells of the Multi heatmap.

Multi-modal analogue of shap_dependence_arrows_*_Single_v4.py. The Multi
heatmap (shap_heatmap_FG_*_Multi_v4) has two stacked panels — a tabular panel
and a graph (node+edge) panel — each with its OWN per-cohort top-K. This
script reproduces the ▲/▼ arrow cells from BOTH panels: for each (cohort,
feature) that is (i) top-K by mean|SHAP| within its block, (ii) a tunable
mechanistic descriptor (MECH_FEATURES), and (iii) |corr(feature value, SHAP)|
>= DIR_THR, it draws one dependence panel:
x = per-compound feature value, y = per-compound SHAP, colored by observed
log k(O3). The trend is the raw evidence behind the heatmap arrow.

Definitions (MECH_FEATURES, COHORT order, TOP_K, DIR_THR) are kept identical to
shap_heatmap_FG_*_Multi_v4 so the arrow set stays in sync.

Inputs:
    shap_results/shap_values_oof_GINE_ImplicitH_Kekule_Multi_v4.xlsx
Outputs:
    shap_results/shap_dependence_arrows_GINE_ImplicitH_Kekule_Multi_v4.png
    shap_results/shap_dependence_arrows_GINE_ImplicitH_Kekule_Multi_v4.pdf
"""

# --- paths (JHM revision) -----------------------------------------------------
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = next(p for p in _HERE.parents if (p / "revisions").is_dir())
_SHAP = _ROOT / "revisions/parent_grouped/JHM_rerun/shap_cohorts/results"
# -----------------------------------------------------------------------------
import os
import math

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAG = "GINE_ImplicitH_Kekule_Multi_v4"

XLSX = str(_SHAP / "shap_values_oof_GINE_full.xlsx")
OUT_STEM = str(_HERE / "figureS5_shap_dependence_multi")
# JHM_TUNED=1: SHAP of the nested-tuned GINE models (nested_tuning/results/shap)
if os.environ.get("JHM_TUNED") == "1":
    _SHAP = _ROOT / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/shap"
    XLSX = str(_SHAP / _Path(XLSX).name)
    OUT_STEM = str(_HERE / "figureS5_shap_dependence_multi_tuned")

# Kept identical to shap_heatmap_FG_*_Multi_v4 so the arrow set matches.
MECH_FEATURES = {
    # node / edge
    "Gasteiger Charge", "Formal Charge", "Fukui f-", "Lone Pair Count",
    "Hybridization", "ortho_sigma", "meta_sigma", "para_sigma",
    "Bond Order (norm)", "Is Conjugated", "Ring Size (norm)", "E/Z Flag",
    # tabular
    "HOMO_eV", "net_hammett_sigma", "reactive_site_sigma_op",
    "global_max_fukui", "most_neg_charge",
}
EXCLUDE_FG = {"Phenol + Arylamine"}
COHORT_ORDER = [
    "Alkene", "Alkylamine", "Phenol/Phenoxide", "Others",
    "Arylamine", "Heteroaromatic", "Aliphatic S", "Aryl Ether",
]
_FG_DISPLAY = {"Heteroaromatic": "Heteroaromatics"}
# Arrow cells with no clean mechanistic reading can be dropped here, e.g.
# EXCLUDE_CELLS = {("Aryl Ether", "Lone Pair Count")}. Empty by default for Multi.
EXCLUDE_CELLS = set()
TOP_K = 3
DIR_THR = 0.2

NCOL = 4
DPI = 300
CM2IN = 1 / 2.54
PANEL_W_CM = 4.6
PANEL_H_CM = 4.2

_RENAME = {
    "net_hammett_sigma": "net Hammett σ", "reactive_site_sigma_op": "Σσ (ortho+para)",
    "most_neg_charge": "most neg. charge", "global_max_fukui": "max. Fukui f⁻",
    "HOMO_eV": "HOMO energy",
    "Gasteiger Charge": "Gasteiger charge", "Hybridization": "hybridization",
    "Formal Charge": "formal charge", "Lone Pair Count": "lone pairs",
    "Fukui f-": "Fukui f⁻ (atom)", "ortho_sigma": "ortho σ", "meta_sigma": "meta σ",
    "para_sigma": "para σ", "Bond Order (norm)": "bond order",
    "Is Conjugated": "conjugated bond", "Ring Size (norm)": "ring size",
    "E/Z Flag": "E/Z configuration",
}

for _p in ["/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/Arial.ttf",
           "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"]:
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        _b = _p.replace("arial.ttf", "arialbd.ttf").replace("Arial.ttf", "Arialbd.ttf")
        if os.path.exists(_b):
            fm.fontManager.addfont(_b)
        break
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

cmap_obs = cm.viridis


def _block(shap_df, fv_df, shap_prefix, fv_prefix):
    """Return (SHAP matrix, feature-value matrix, feature names) for one block."""
    scols = [c for c in shap_df.columns if c.startswith(shap_prefix)]
    names = [c[len(shap_prefix):] for c in scols]
    fcols = [f"{fv_prefix}{n}" for n in names]
    S = shap_df[scols].values.astype(float)
    F = fv_df[fcols].values.astype(float)
    return S, F, names


def _load():
    ns = pd.read_excel(XLSX, "Node_SHAP")
    es = pd.read_excel(XLSX, "Edge_SHAP")
    ts = pd.read_excel(XLSX, "Tabular_SHAP")
    nf = pd.read_excel(XLSX, "Node_FeatVal")
    ef = pd.read_excel(XLSX, "Edge_FeatVal")
    tf = pd.read_excel(XLSX, "Tab_FeatVal")

    nS, nF, nN = _block(ns, nf, "node_SHAP_", "node_fv_")
    eS, eF, eN = _block(es, ef, "edge_SHAP_", "edge_fv_")
    tS, tF, tN = _block(ts, tf, "tab_SHAP_", "tab_fv_")

    graph = {"S": np.hstack([nS, eS]), "F": np.hstack([nF, eF]), "names": nN + eN}
    tab = {"S": tS, "F": tF, "names": tN}
    fg = ns["FG_class"].values
    obs = ns["Observed"].values.astype(float)
    return graph, tab, fg, obs


def _arrow_cells(blocks, fg):
    """Per cohort, per block: top-K mean|SHAP| mechanistic features with
    |corr(fv, SHAP)| >= DIR_THR. Mirrors the two-panel heatmap arrow logic."""
    cells = []
    for g in COHORT_ORDER:
        if g in EXCLUDE_FG:
            continue
        m = (fg == g)
        if m.sum() < 5:
            continue
        for blk in blocks:
            S, F, names = blk["S"], blk["F"], blk["names"]
            imp = np.abs(S[m]).mean(0)
            for i in np.argsort(imp)[::-1][:TOP_K]:
                if names[i] not in MECH_FEATURES:
                    continue
                if (g, names[i]) in EXCLUDE_CELLS:
                    continue
                f, s = F[m, i], S[m, i]
                if f.std() < 1e-9 or s.std() < 1e-9:
                    continue
                r = float(np.corrcoef(f, s)[0, 1])
                if abs(r) >= DIR_THR:
                    cells.append({"cohort": g, "feat": names[i], "fi": i, "r": r, "blk": blk})
    return cells


def main():
    if not os.path.exists(XLSX):
        raise FileNotFoundError(f"Missing SHAP workbook: {XLSX}")
    graph, tab, fg, obs = _load()
    cells = _arrow_cells([graph, tab], fg)
    print(f"{len(cells)} arrow cells:")
    for c in cells:
        kind = "tab" if c["blk"] is tab else "graph"
        print(f"  {c['cohort']:<18} {c['feat']:<22} [{kind}] r={c['r']:+.2f}")
    if not cells:
        print("No arrow cells; nothing to plot.")
        return

    n = len(cells)
    ncol = min(NCOL, n)
    nrow = math.ceil(n / ncol)
    vmin, vmax = np.nanpercentile(obs, [2, 98])

    fig, axes = plt.subplots(
        nrow, ncol,
        figsize=(ncol * PANEL_W_CM * CM2IN, nrow * PANEL_H_CM * CM2IN), dpi=DPI,
    )
    axes = np.atleast_1d(axes).ravel()
    letters = "abcdefghijklmnopqrstuvwxyz"
    sc = None
    for idx, c in enumerate(cells):
        ax = axes[idx]
        m = (fg == c["cohort"])
        x, y, col = c["blk"]["F"][m, c["fi"]], c["blk"]["S"][m, c["fi"]], obs[m]
        sc = ax.scatter(x, y, c=col, cmap=cmap_obs, vmin=vmin, vmax=vmax,
                        s=10, alpha=0.85, linewidths=0)
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, b * xs + a, color="#333333", lw=0.8, ls="--", alpha=0.8)
        ax.axhline(0, color="black", lw=0.5, alpha=0.6)
        arrow = "▲" if c["r"] > 0 else "▼"
        ax.text(0.04, 0.96, f"{arrow} r = {c['r']:+.2f}", transform=ax.transAxes,
                fontsize=6.5, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        disp = _FG_DISPLAY.get(c["cohort"], c["cohort"])
        ax.set_title(f"({letters[idx]}) {disp}", fontsize=7, fontweight="bold", loc="left", pad=2)
        ax.set_xlabel(_RENAME.get(c["feat"], c["feat"]), fontsize=6.5)
        if idx % ncol == 0:
            ax.set_ylabel("SHAP (log k units)", fontsize=6.5)
        ax.tick_params(labelsize=5.5)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.tight_layout(rect=[0, 0, 0.92, 1])
    cax = fig.add_axes([0.94, 0.30, 0.012, 0.40])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("observed log k (O₃)", fontsize=6.5)
    cbar.ax.tick_params(labelsize=5.5)

    out_png = OUT_STEM + ".png"
    out_pdf = OUT_STEM + ".pdf"
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
