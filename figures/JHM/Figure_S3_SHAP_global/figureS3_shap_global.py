"""JHM Figure S3: global SHAP attribution, multi-modal (a-d) and single-modal (e-f) GINE.

One script for the figure that was previously assembled from two outputs:
    explain/GINE_ImplicitH_Kekule_Multi_v4/shap_combined_2x2_GINE_ImplicitH_Kekule_Multi_v4.py  (a-d)
    explain/GINE_ImplicitH_Kekule_Single_v4/shap_combined_1x2_GINE_ImplicitH_Kekule_Single_v4.py (e-f)
The drawing functions, colors, feature names, panel sizes and ordering (mean |SHAP| within each
panel) are those of the originals; one feature-value colorbar is shared by all beeswarms.

    (a) multi tabular beeswarm      (b) multi tabular mean |SHAP|     (e) single node+edge beeswarm
    (c) multi node+edge beeswarm    (d) multi node+edge mean |SHAP|   (f) single node+edge mean |SHAP|

Data: held-out GradientSHAP, revisions/parent_grouped/JHM_rerun/shap_cohorts/results/
      shap_values_oof_GINE_full.xlsx (multi), shap_values_oof_GINE_graph.xlsx (single).
      One row = one species: SHAP averaged over the 12 models for which it was held out.
Output: figureS3_shap_global.png / .pdf (this folder)
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "revisions").is_dir())
SHAP = ROOT / "revisions/parent_grouped/JHM_rerun/shap_cohorts/results"
MULTI_XLSX = SHAP / "shap_values_oof_GINE_full.xlsx"
SINGLE_XLSX = SHAP / "shap_values_oof_GINE_graph.xlsx"
OUT_STEM = HERE / "figureS3_shap_global"
# JHM_TUNED=1: SHAP of the nested-tuned GINE models (nested_tuning/results/shap)
if os.environ.get("JHM_TUNED") == "1":
    SHAP = ROOT / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/shap"
    MULTI_XLSX = SHAP / "shap_values_oof_GINE_full.xlsx"
    SINGLE_XLSX = SHAP / "shap_values_oof_GINE_graph.xlsx"
    OUT_STEM = HERE / "figureS3_shap_global_tuned"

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
from matplotlib.lines import Line2D

# sizes of the original panels (cm)
PANEL_W_CM = 6.0
LEFT_LABEL_CM = 4.0
GAP_CM = 0.4
BLOCK_GAP_CM = 1.2          # between the multi (a-d) and single (e-f) blocks
RIGHT_PAD_CM = 1.6          # colorbar
FIG_H_CM = 20.0
DPI = 300
SEED = 0
CM2IN = 1 / 2.54
BLOCK_W_CM = LEFT_LABEL_CM + PANEL_W_CM + GAP_CM + PANEL_W_CM
FIG_W_CM = 2 * BLOCK_W_CM + BLOCK_GAP_CM + RIGHT_PAD_CM

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/Arial.ttf",
           "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        bold = _p.replace("arial.ttf", "arialbd.ttf").replace("Arial.ttf", "Arialbd.ttf")
        if os.path.exists(bold):
            fm.fontManager.addfont(bold)
        break
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

cmap_bee = cm.RdBu_r
BAR_COLOR = "#4C72B0"
BAR_COLOR_EDGE = "#9AA0A6"

_RENAME = {
    "net_hammett_sigma": "net Hammett σ",
    "reactive_site_sigma_op": "Σσ (ortho+para, reactive site)",
    "n_nitrogen": "N atom count",
    "most_neg_charge": "most negative partial charge",
    "global_max_fukui": "max. Fukui f⁻",
    "TPSA": "TPSA",
    "HOMO_eV": "HOMO energy (eV)",
    "n_aliphatic_CC": "aliphatic C=C count",
    "n_aromatic_rings": "aromatic ring count",
    "Group": "group (periodic table)",
    "Period": "period (periodic table)",
    "Electronegativity": "electronegativity (Pauling)",
    "Covalent Radius": "covalent radius",
    "Valence e-": "valence electrons",
    "Ionization Energy": "ionization energy",
    "Electron Affinity": "electron affinity",
    "Density": "density",
    "Atomic Mass": "atomic mass",
    "Atomic Volume": "atomic volume",
    "Gasteiger Charge": "Gasteiger charge",
    "Hybridization": "hybridization",
    "Formal Charge": "formal charge",
    "Is Aromatic": "aromatic atom",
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


def load(xlsx, with_tab):
    """Graph block (node + edge columns) and, for the multi-modal model, the tabular block."""
    sheets = pd.read_excel(xlsx, sheet_name=None)
    out = {}
    blocks = [("node", "Node_SHAP", "Node_FeatVal"), ("edge", "Edge_SHAP", "Edge_FeatVal")]
    for kind, s_sheet, f_sheet in blocks + ([("tab", "Tabular_SHAP", "Tab_FeatVal")] if with_tab else []):
        cols = [c for c in sheets[s_sheet].columns if c.startswith(f"{kind}_SHAP_")]
        names = [c[len(f"{kind}_SHAP_"):] for c in cols]
        out[kind] = (sheets[s_sheet][cols].to_numpy(float),
                     sheets[f_sheet][[f"{kind}_fv_{n}" for n in names]].to_numpy(float),
                     [_RENAME.get(n, n) for n in names])
    (nS, nF, nN), (eS, eF, eN) = out["node"], out["edge"]
    graph = (np.hstack([nS, eS]), np.hstack([nF, eF]), nN + eN,
             set(range(len(nN), len(nN) + len(eN))))
    return graph, out.get("tab")


def _draw_beeswarm(ax, shap_values, feat_values, names, order, label_fontsize=8, edge_indices=None):
    n_feat = shap_values.shape[1]
    rng = np.random.default_rng(SEED)
    for rank, fi in enumerate(order):
        shap_vals = shap_values[:, fi]
        fv = feat_values[:, fi]
        fv_norm = (fv - fv.min()) / (fv.max() - fv.min() + 1e-9)
        jitter = rng.uniform(-0.30, 0.30, len(shap_vals))
        ax.scatter(shap_vals, np.full(len(shap_vals), rank) + jitter,
                   c=[cmap_bee(v) for v in fv_norm], s=8, alpha=0.75, linewidths=0)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([names[i] for i in order], fontsize=label_fontsize)
    if edge_indices is not None:
        for tick, fi in zip(ax.get_yticklabels(), order):
            tick.set_color("#888888" if fi in edge_indices else "black")
    ax.axvline(0, color="black", lw=0.7)
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.tick_params(axis="x", labelsize=label_fontsize)


def _draw_bar(ax, shap_values, order, label_fontsize=8, edge_indices=None):
    n_feat = shap_values.shape[1]
    vals = np.abs(shap_values).mean(axis=0)[order]
    colors = ([BAR_COLOR_EDGE if fi in edge_indices else BAR_COLOR for fi in order]
              if edge_indices is not None else BAR_COLOR)
    ax.barh(range(n_feat), vals, color=colors, edgecolor="none", height=0.75)
    plt.setp(ax.get_yticklabels(), visible=False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=label_fontsize)
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.set_axisbelow(True)


def _letter(ax, s, beeswarm):
    x = -LEFT_LABEL_CM / PANEL_W_CM * 0.95 if beeswarm else -0.02
    ax.text(x, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def main():
    (mS, mF, mN, m_edge), (tS, tF, tN) = load(MULTI_XLSX, True)
    (sS, sF, sN, s_edge), _ = load(SINGLE_XLSX, False)
    assert mN == sN, "node/edge feature lists differ between the two workbooks"

    fig = plt.figure(figsize=(FIG_W_CM * CM2IN, FIG_H_CM * CM2IN), dpi=DPI)
    top, bottom = 0.965, 0.07
    w = lambda cm_: cm_ / FIG_W_CM  # noqa: E731
    gs_m = gridspec.GridSpec(2, 2, height_ratios=[len(tN), len(mN)], hspace=0.10,
                             wspace=GAP_CM / PANEL_W_CM, left=w(LEFT_LABEL_CM),
                             right=w(BLOCK_W_CM), top=top, bottom=bottom)
    x0 = BLOCK_W_CM + BLOCK_GAP_CM
    gs_s = gridspec.GridSpec(1, 2, wspace=GAP_CM / PANEL_W_CM, left=w(x0 + LEFT_LABEL_CM),
                             right=w(x0 + BLOCK_W_CM), top=top, bottom=bottom)
    ax_a = fig.add_subplot(gs_m[0, 0])
    ax_b = fig.add_subplot(gs_m[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs_m[1, 0], sharex=ax_a)
    ax_d = fig.add_subplot(gs_m[1, 1], sharey=ax_c)
    ax_e = fig.add_subplot(gs_s[0, 0])
    ax_f = fig.add_subplot(gs_s[0, 1], sharey=ax_e)

    t_order = np.argsort(np.abs(tS).mean(axis=0))
    m_order = np.argsort(np.abs(mS).mean(axis=0))
    s_order = np.argsort(np.abs(sS).mean(axis=0))
    _draw_beeswarm(ax_a, tS, tF, tN, t_order)
    _draw_bar(ax_b, tS, t_order)
    _draw_beeswarm(ax_c, mS, mF, mN, m_order, edge_indices=m_edge)
    _draw_bar(ax_d, mS, m_order, edge_indices=m_edge)
    _draw_beeswarm(ax_e, sS, sF, sN, s_order, edge_indices=s_edge)
    _draw_bar(ax_f, sS, s_order, edge_indices=s_edge)

    # x ranges as in the originals: shared within the multi block, separate for the single block
    xm = max(abs(mS).max(), abs(tS).max()) * 1.03
    ax_a.set_xlim(-xm, xm)
    ax_c.set_xlim(-xm, xm)
    xs = abs(sS).max() * 1.03
    ax_e.set_xlim(-xs, xs)
    bm = max(np.abs(tS).mean(0).max(), np.abs(mS).mean(0).max()) * 1.05
    ax_b.set_xlim(0, bm)
    ax_d.set_xlim(0, bm)
    ax_f.set_xlim(0, np.abs(sS).mean(0).max() * 1.05)
    plt.setp(ax_a.get_xticklabels(), visible=False)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    ax_a.set_title("Tabular features", fontsize=9, fontweight="bold", loc="left", pad=4)
    ax_c.set_title("Node + Edge features", fontsize=9, fontweight="bold", loc="left", pad=4)
    ax_e.set_title("Node + Edge features", fontsize=9, fontweight="bold", loc="left", pad=4)
    for ax in (ax_c, ax_e):
        ax.set_xlabel("SHAP value (log k units)", fontsize=9)
    for ax in (ax_d, ax_f):
        ax.set_xlabel("mean |SHAP|", fontsize=9)
    ax_c.legend(handles=[Line2D([], [], color="black", lw=0, marker="s", markersize=5, label="atom (node)"),
                         Line2D([], [], color="#888888", lw=0, marker="s", markersize=5, label="bond (edge)")],
                loc="lower right", fontsize=7, frameon=True, framealpha=0.8,
                handlelength=0.8, handletextpad=0.4, borderpad=0.5)
    for ax, s, bee in ((ax_a, "(a)", True), (ax_b, "(b)", False), (ax_c, "(c)", True),
                       (ax_d, "(d)", False), (ax_e, "(e)", True), (ax_f, "(f)", False)):
        _letter(ax, s, bee)

    cax = fig.add_axes([w(FIG_W_CM - RIGHT_PAD_CM) + 0.006, 0.33, 0.007, 0.40])
    sm = plt.cm.ScalarMappable(cmap=cmap_bee, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Feature value (norm.)", fontsize=8)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Low", "Mid", "High"])
    cbar.ax.tick_params(labelsize=7)

    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_STEM}.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"multi n={len(mS)}, single n={len(sS)}")
    for lab, S, N in (("multi tabular", tS, tN), ("multi graph", mS, mN), ("single graph", sS, sN)):
        imp = np.abs(S).mean(0)
        print(lab, "top:", ", ".join(f"{N[i]} {imp[i]:.3f}" for i in np.argsort(imp)[::-1][:5]))


if __name__ == "__main__":
    main()
