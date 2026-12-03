"""
Combined SHAP figure (2x2 layout) for GINE ImplicitH_delocalized Multi v4.

Layout:
    (a) Tabular beeswarm          (b) Tabular mean |SHAP| bar
    (c) Node+Edge beeswarm        (d) Node+Edge mean |SHAP| bar

Y-axis (feature ordering by mean |SHAP|) is shared row-wise so labels appear
only on the left panels. Each panel is ~8 cm wide.
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
_sys.path.insert(0, str(model_dir("GINE_ImplicitH_delocalized_Multi_v4")))  # mol_features_GINE_ImplicitH_delocalized_Multi_v4
# -----------------------------------------------------------------------------
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.lines import Line2D

TAG = "GINE_ImplicitH_delocalized_Multi_v4"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHAP_DIR = os.path.join(
    str(RESULTS_ROOT),
    f"results_{TAG}",
    "shap_results",
)
XLSX = os.path.join(SHAP_DIR, f"shap_values_oof_{TAG}.xlsx")

PANEL_W_CM = 6.0
LEFT_LABEL_CM = 4.0
RIGHT_PAD_CM = 1.6
GAP_CM = 0.4
FIG_W_CM = LEFT_LABEL_CM + PANEL_W_CM + GAP_CM + PANEL_W_CM + RIGHT_PAD_CM
FIG_H_CM = 20.0
DPI = 300
SEED = 0
CM2IN = 1 / 2.54

_ARIAL_CANDIDATES = [
    "/mnt/c/Windows/Fonts/arial.ttf",
    "/mnt/c/Windows/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
]
for _p in _ARIAL_CANDIDATES:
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

node_shap_df = pd.read_excel(XLSX, sheet_name="Node_SHAP")
edge_shap_df = pd.read_excel(XLSX, sheet_name="Edge_SHAP")
tab_shap_df  = pd.read_excel(XLSX, sheet_name="Tabular_SHAP")
node_fv_df   = pd.read_excel(XLSX, sheet_name="Node_FeatVal")
edge_fv_df   = pd.read_excel(XLSX, sheet_name="Edge_FeatVal")
tab_fv_df    = pd.read_excel(XLSX, sheet_name="Tab_FeatVal")

node_shap_cols = [c for c in node_shap_df.columns if c.startswith("node_SHAP_")]
edge_shap_cols = [c for c in edge_shap_df.columns if c.startswith("edge_SHAP_")]
tab_shap_cols  = [c for c in tab_shap_df.columns  if c.startswith("tab_SHAP_")]

node_shaps = node_shap_df[node_shap_cols].values
edge_shaps = edge_shap_df[edge_shap_cols].values
tab_shaps  = tab_shap_df[tab_shap_cols].values
node_fvs   = node_fv_df[[f"node_fv_{c[len('node_SHAP_'):]}" for c in node_shap_cols]].values
edge_fvs   = edge_fv_df[[f"edge_fv_{c[len('edge_SHAP_'):]}" for c in edge_shap_cols]].values
tab_fvs    = tab_fv_df[[f"tab_fv_{c[len('tab_SHAP_'):]}"   for c in tab_shap_cols]].values

graph_shaps = np.hstack([node_shaps, edge_shaps])
graph_fvs   = np.hstack([node_fvs,   edge_fvs])

_RENAME = {
    "net_hammett_sigma":          "net Hammett σ",
    "reactive_site_sigma_op":     "Σσ (ortho+para, reactive site)",
    "n_nitrogen":                 "N atom count",
    "most_neg_charge":            "most negative partial charge",
    "global_max_fukui":           "max. Fukui f⁻",
    "TPSA":                       "TPSA",
    "HOMO_eV":                    "HOMO energy (eV)",
    "n_aliphatic_CC":             "aliphatic C=C count",
    "n_aromatic_rings":           "aromatic ring count",
    "Group":                      "group (periodic table)",
    "Period":                     "period (periodic table)",
    "Electronegativity":          "electronegativity (Pauling)",
    "Covalent Radius":            "covalent radius",
    "Valence e-":                 "valence electrons",
    "Ionization Energy":          "ionization energy",
    "Electron Affinity":          "electron affinity",
    "Density":                    "density",
    "Atomic Mass":                "atomic mass",
    "Atomic Volume":              "atomic volume",
    "Gasteiger Charge":           "Gasteiger charge",
    "Hybridization":              "hybridization",
    "Formal Charge":              "formal charge",
    "Is Aromatic":                "aromatic atom",
    "Lone Pair Count":            "lone pair count",
    "Fukui f-":                   "Fukui f⁻",
    "Bond Order (norm)":          "bond order",
    "Is Conjugated":              "conjugated bond",
    "Ring Size (norm)":           "ring size",
    "E/Z Flag":                   "E/Z configuration",
}


def _rename(names):
    return [_RENAME.get(n, n) for n in names]


graph_names = _rename(
    [c[len("node_SHAP_"):] for c in node_shap_cols] +
    [c[len("edge_SHAP_"):] for c in edge_shap_cols]
)
tab_names = _rename([c[len("tab_SHAP_"):] for c in tab_shap_cols])


def _draw_beeswarm(ax, shap_values, feat_values, names, order, label_fontsize=8, edge_indices=None):
    n_feat = shap_values.shape[1]
    rng = np.random.default_rng(SEED)
    for rank, fi in enumerate(order):
        shap_vals = shap_values[:, fi]
        fv = feat_values[:, fi]
        fv_norm = (fv - fv.min()) / (fv.max() - fv.min() + 1e-9)
        jitter = rng.uniform(-0.30, 0.30, len(shap_vals))
        ax.scatter(
            shap_vals,
            np.full(len(shap_vals), rank) + jitter,
            c=[cmap_bee(v) for v in fv_norm],
            s=8,
            alpha=0.75,
            linewidths=0,
        )
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([names[i] for i in order], fontsize=label_fontsize)
    if edge_indices is not None:
        edge_set = set(edge_indices)
        for tick, fi in zip(ax.get_yticklabels(), order):
            tick.set_color("#888888" if fi in edge_set else "black")
    ax.axvline(0, color="black", lw=0.7)
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.tick_params(axis="x", labelsize=label_fontsize)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def _draw_bar(ax, shap_values, order, label_fontsize=8, edge_indices=None):
    n_feat = shap_values.shape[1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    vals = mean_abs[order]
    if edge_indices is not None:
        colors = [BAR_COLOR_EDGE if fi in edge_indices else BAR_COLOR for fi in order]
    else:
        colors = BAR_COLOR
    ax.barh(range(n_feat), vals, color=colors, edgecolor="none", height=0.75)
    plt.setp(ax.get_yticklabels(), visible=False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=label_fontsize)
    ax.grid(axis="x", linestyle=":", alpha=0.4, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


xmin = min(graph_shaps.min(), tab_shaps.min())
xmax = max(graph_shaps.max(), tab_shaps.max())
xabs = max(abs(xmin), abs(xmax)) * 1.03
xlim_bee = (-xabs, xabs)

fig = plt.figure(figsize=(FIG_W_CM * CM2IN, FIG_H_CM * CM2IN), dpi=DPI)

left_frac  = LEFT_LABEL_CM / FIG_W_CM
right_frac = 1 - RIGHT_PAD_CM / FIG_W_CM
wspace     = GAP_CM / PANEL_W_CM

gs = gridspec.GridSpec(
    2, 2,
    height_ratios=[len(tab_names), len(graph_names)],
    width_ratios=[1, 1],
    hspace=0.10, wspace=wspace,
    left=left_frac, right=right_frac, top=0.965, bottom=0.07,
)
ax_tab_bee = fig.add_subplot(gs[0, 0])
ax_tab_bar = fig.add_subplot(gs[0, 1], sharey=ax_tab_bee)
ax_g_bee   = fig.add_subplot(gs[1, 0], sharex=ax_tab_bee)
ax_g_bar   = fig.add_subplot(gs[1, 1], sharey=ax_g_bee)

cax = fig.add_axes([right_frac + 0.012, 0.33, 0.014, 0.40])

tab_order   = np.argsort(np.abs(tab_shaps).mean(axis=0))
graph_order = np.argsort(np.abs(graph_shaps).mean(axis=0))
edge_indices = set(range(len(node_shap_cols), len(node_shap_cols) + len(edge_shap_cols)))

_draw_beeswarm(ax_tab_bee, tab_shaps,   tab_fvs,   tab_names,   tab_order,   label_fontsize=8)
_draw_beeswarm(ax_g_bee,   graph_shaps, graph_fvs, graph_names, graph_order, label_fontsize=8,
               edge_indices=edge_indices)
_draw_bar(ax_tab_bar, tab_shaps,   tab_order,   label_fontsize=8)
_draw_bar(ax_g_bar,   graph_shaps, graph_order, label_fontsize=8, edge_indices=edge_indices)

ax_tab_bee.set_xlim(xlim_bee)
ax_g_bee.set_xlim(xlim_bee)

bar_xmax = max(np.abs(tab_shaps).mean(axis=0).max(), np.abs(graph_shaps).mean(axis=0).max()) * 1.05
ax_tab_bar.set_xlim(0, bar_xmax)
ax_g_bar.set_xlim(0, bar_xmax)

plt.setp(ax_tab_bee.get_xticklabels(), visible=False)
plt.setp(ax_tab_bar.get_xticklabels(), visible=False)

ax_tab_bee.set_title("Tabular features",    fontsize=9, fontweight="bold", loc="left", pad=4)
ax_g_bee.set_title("Node + Edge features", fontsize=9, fontweight="bold", loc="left", pad=4)

ax_g_bee.set_xlabel("SHAP value (log k units)", fontsize=9)
ax_g_bar.set_xlabel("mean |SHAP|",              fontsize=9)

ax_g_bee.legend(
    handles=[
        Line2D([], [], color="black",   lw=0, marker="s", markersize=5, label="atom (node)"),
        Line2D([], [], color="#888888", lw=0, marker="s", markersize=5, label="bond (edge)"),
    ],
    loc="lower right", fontsize=7, frameon=True, framealpha=0.8,
    handlelength=0.8, handletextpad=0.4, borderpad=0.5,
)

ax_tab_bee.text(
    -LEFT_LABEL_CM / PANEL_W_CM * 0.95, 1.02, "(a)",
    transform=ax_tab_bee.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left",
)
ax_tab_bar.text(
    -0.02, 1.02, "(b)",
    transform=ax_tab_bar.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left",
)
ax_g_bee.text(
    -LEFT_LABEL_CM / PANEL_W_CM * 0.95, 1.02, "(c)",
    transform=ax_g_bee.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left",
)
ax_g_bar.text(
    -0.02, 1.02, "(d)",
    transform=ax_g_bar.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left",
)

sm = plt.cm.ScalarMappable(cmap=cmap_bee, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig.colorbar(sm, cax=cax)
cbar.set_label("Feature value (norm.)", fontsize=8)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(["Low", "Mid", "High"])
cbar.ax.tick_params(labelsize=7)

out_png = os.path.join(SHAP_DIR, f"shap_combined_2x2_{TAG}.png")
out_pdf = os.path.join(SHAP_DIR, f"shap_combined_2x2_{TAG}.pdf")
fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
