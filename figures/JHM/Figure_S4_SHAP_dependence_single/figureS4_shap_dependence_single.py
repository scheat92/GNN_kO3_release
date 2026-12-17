"""
JHM revision copy of explain/GINE_ImplicitH_Kekule_Single_v4/shap_dependence_arrows_GINE_ImplicitH_Kekule_Single_v4.py: data = held-out GradientSHAP of GINE_graph
(revisions/parent_grouped/JHM_rerun/shap_cohorts); only paths changed.

SHAP dependence panels for the directional (▲/▼) cells of the main-text heatmap.

For each (cohort, feature) cell that carries a direction arrow in
shap_heatmap_FG_* (a tunable mechanistic descriptor that is top-3 in that cohort
with |corr(feature value, SHAP)| >= 0.2), this draws one dependence panel:
x = per-compound feature value, y = per-compound SHAP value, points colored by
the observed log k(O3). The visible trend is the raw evidence behind the ▲/▼
markers in the heatmap and maps to one mechanistic sentence per panel.

Cells whose direction has no clean mechanistic reading are excluded
(EXCLUDE_CELLS) and left to the full picture in Fig 7 / the heatmap; e.g. lone
pair count flips sign between cohorts (Others +, Aryl Ether -), indicating a
cohort-composition confound rather than a transferable mechanism.

Inputs:
    shap_results/shap_values_oof_GINE_ImplicitH_Kekule_Single_v4.xlsx

Outputs:
    shap_results/shap_dependence_arrows_GINE_ImplicitH_Kekule_Single_v4.png
    shap_results/shap_dependence_arrows_GINE_ImplicitH_Kekule_Single_v4.pdf
"""

# --- paths (JHM revision) -----------------------------------------------------
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = next(p for p in _HERE.parents if (p / "revisions").is_dir())
_SHAP = _ROOT / "revisions/parent_grouped/JHM_rerun/shap_cohorts/results"
# -----------------------------------------------------------------------------
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec


TAG = "GINE_ImplicitH_Kekule_Single_v4"

XLSX = str(_SHAP / "shap_values_oof_GINE_graph.xlsx")
OUT_STEM = str(_HERE / "figureS4_shap_dependence_single")
# JHM_TUNED=1: SHAP of the nested-tuned GINE models (nested_tuning/results/shap)
if os.environ.get("JHM_TUNED") == "1":
    _SHAP = _ROOT / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/shap"
    XLSX = str(_SHAP / _Path(XLSX).name)
    OUT_STEM = str(_HERE / "figureS4_shap_dependence_single_tuned")

# Same definitions as the heatmap, so the arrow set stays in sync.
MECH_FEATURES = {
    "Gasteiger Charge", "Formal Charge", "Fukui f-", "Lone Pair Count",
    "Hybridization", "ortho_sigma", "meta_sigma", "para_sigma",
    "Bond Order (norm)", "Is Conjugated", "Ring Size (norm)", "E/Z Flag",
}
EXCLUDE_FG = {"Phenol + Arylamine"}
COHORT_ORDER = [
    "Alkene", "Alkylamine", "Phenol/Phenoxide", "Others",
    "Arylamine", "Heteroaromatic", "Aliphatic S", "Aryl Ether",
]
_FG_DISPLAY = {"Heteroaromatic": "Heteroaromatics"}
# Arrow cells to drop (no clean mechanistic reading). lone pair count flips sign
# between cohorts (Others +, Aryl Ether -) -> composition confound, not mechanism.
EXCLUDE_CELLS = set()   # JHM revision: every ▲/▼ cell of Figure 7c is drawn. With the
# held-out data the original exclusions would drop only (Aryl Ether, Lone Pair Count), and the
# sign flip that motivated them (Others +, Aryl Ether -) is no longer present.
TOP_K = 3
DIR_THR = 0.2

NCOL = 3                # rows follow from the number of cells
FIG_W_CM = 17.0
ROW_H_CM = 4.65          # figure height = TOP + BOTTOM + rows x ROW_H
LEFT_CM = 1.7
RIGHT_CM = 2.2
TOP_CM = 0.7
BOTTOM_CM = 1.2
WSPACE_CM = 1.6
HSPACE_CM = 1.9
DPI = 300
CM2IN = 1 / 2.54

_RENAME = {
    "Gasteiger Charge": "Gasteiger charge",
    "Hybridization": "hybridization",
    "Formal Charge": "formal charge",
    "Lone Pair Count": "lone pair count",
    "Fukui f-": "Fukui f⁻",
    "ortho_sigma": "ortho σ",
    "meta_sigma": "meta σ",
    "para_sigma": "para σ",
    "Bond Order (norm)": "bond order",
    "Is Conjugated": "conjugated bond",
    "Ring Size (norm)": "ring size",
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


def _check_input():
    if not os.path.exists(XLSX):
        raise FileNotFoundError(f"Missing SHAP workbook: {XLSX}")


def _load():
    ns = pd.read_excel(XLSX, "Node_SHAP")
    es = pd.read_excel(XLSX, "Edge_SHAP")
    nf = pd.read_excel(XLSX, "Node_FeatVal")
    ef = pd.read_excel(XLSX, "Edge_FeatVal")
    ncols = [c for c in ns.columns if c.startswith("node_SHAP_")]
    ecols = [c for c in es.columns if c.startswith("edge_SHAP_")]
    S = np.hstack([ns[ncols].values, es[ecols].values])
    F = np.hstack([
        nf[[f"node_fv_{c[len('node_SHAP_'):]}" for c in ncols]].values,
        ef[[f"edge_fv_{c[len('edge_SHAP_'):]}" for c in ecols]].values,
    ])
    names = ([c[len("node_SHAP_"):] for c in ncols]
             + [c[len("edge_SHAP_"):] for c in ecols])
    fg = ns["FG_class"]
    obs = ns["Observed"].values.astype(float)
    return S, F, names, fg, obs


def _arrow_cells(S, F, names, fg):
    """Reproduce the heatmap's ▲/▼ cells: per cohort, top-3 features that are
    mechanistic and have |corr(fv, SHAP)| >= DIR_THR."""
    cells = []
    for g in COHORT_ORDER:
        if g in EXCLUDE_FG:
            continue
        m = (fg == g).values
        if m.sum() < 5:
            continue
        Sg, Fg = S[m], F[m]
        imp = np.abs(Sg).mean(0)
        for i in np.argsort(imp)[::-1][:TOP_K]:
            if names[i] not in MECH_FEATURES:
                continue
            f, s = Fg[:, i], Sg[:, i]
            if f.std() < 1e-9 or s.std() < 1e-9:
                continue
            if (g, names[i]) in EXCLUDE_CELLS:
                continue
            r = float(np.corrcoef(f, s)[0, 1])
            if abs(r) >= DIR_THR:
                cells.append({"cohort": g, "feat": names[i], "fi": i, "r": r})
    return cells


def main():
    _check_input()
    S, F, names, fg, obs = _load()
    cells = _arrow_cells(S, F, names, fg)
    print(f"{len(cells)} arrow cells:")
    for c in cells:
        print(f"  {c['cohort']:<18} {c['feat']:<16} r={c['r']:+.2f}")

    vmin, vmax = np.nanpercentile(obs, [2, 98])

    NROW = -(-len(cells) // NCOL)
    FIG_H_CM = TOP_CM + BOTTOM_CM + NROW * ROW_H_CM
    fig = plt.figure(figsize=(FIG_W_CM * CM2IN, FIG_H_CM * CM2IN), dpi=DPI)
    panel_w = (FIG_W_CM - LEFT_CM - RIGHT_CM - (NCOL - 1) * WSPACE_CM) / NCOL
    panel_h = (FIG_H_CM - TOP_CM - BOTTOM_CM - (NROW - 1) * HSPACE_CM) / NROW
    gs = gridspec.GridSpec(
        NROW, NCOL,
        left=LEFT_CM / FIG_W_CM, right=1 - RIGHT_CM / FIG_W_CM,
        top=1 - TOP_CM / FIG_H_CM, bottom=BOTTOM_CM / FIG_H_CM,
        wspace=WSPACE_CM / panel_w, hspace=HSPACE_CM / panel_h,
    )

    letters = "abcdefgh"
    sc = None
    for idx, c in enumerate(cells):
        r_, cc = divmod(idx, NCOL)
        ax = fig.add_subplot(gs[r_, cc])
        m = (fg == c["cohort"]).values
        x = F[m, c["fi"]]
        y = S[m, c["fi"]]
        col = obs[m]
        sc = ax.scatter(x, y, c=col, cmap=cmap_obs, vmin=vmin, vmax=vmax,
                        s=10, alpha=0.85, linewidths=0)
        # linear guide
        b, a = np.polyfit(x, y, 1)[0], np.polyfit(x, y, 1)[1]
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, b * xs + a, color="#333333", lw=0.8, ls="--", alpha=0.8)
        ax.axhline(0, color="black", lw=0.5, alpha=0.6)

        arrow = "▲" if c["r"] > 0 else "▼"
        ax.text(0.04, 0.96, f"{arrow} r = {c['r']:+.2f}", transform=ax.transAxes,
                fontsize=7, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

        disp = _FG_DISPLAY.get(c["cohort"], c["cohort"])
        ax.set_title(f"({letters[idx]}) {disp}", fontsize=7.5, fontweight="bold",
                     loc="left", pad=2)
        ax.set_xlabel(_RENAME.get(c["feat"], c["feat"]), fontsize=7)
        if cc == 0:
            ax.set_ylabel("SHAP (log k units)", fontsize=7)
        ax.tick_params(labelsize=6)

    # hide unused cells
    for idx in range(len(cells), NROW * NCOL):
        r_, cc = divmod(idx, NCOL)
        fig.add_subplot(gs[r_, cc]).axis("off")

    right_frac = 1 - RIGHT_CM / FIG_W_CM
    cax = fig.add_axes([right_frac + 0.02, 0.30, 0.013, 0.40])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("observed log k (O₃)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    out_png = OUT_STEM + ".png"
    out_pdf = OUT_STEM + ".pdf"
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
