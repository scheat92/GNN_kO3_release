"""
shap_heatmap_FG_GINE_ImplicitH_Kekule_Multi_v4.py
======================================================
Clustered heatmap: signed mean SHAP by functional group.

Two vertically stacked panels sharing the same column (FG) clustering:
  (a)  tabular features × FG groups
  (b) graph features    × FG groups   (node + edge)

Figure size: 8 × 16 cm  (one journal column).
- Hierarchical clustering applied to columns.
- Column order fixed from combined matrix clustering → (a) and (b) share the same FG order.
- Top-3 |SHAP| per column annotated with *.
- "Phenol + Arylamine" excluded (n=1).

Output:
    shap_results/shap_heatmap_FG_GINE_ImplicitH_Kekule_Multi_v4.png
    shap_results/shap_heatmap_FG_GINE_ImplicitH_Kekule_Multi_v4.pdf
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
_sys.path.insert(0, str(model_dir("GINE_ImplicitH_Kekule_Multi_v4")))  # mol_features_GINE_ImplicitH_Kekule_Multi_v4
# -----------------------------------------------------------------------------
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from scipy.cluster.hierarchy import dendrogram, linkage

# ── Paths ──────────────────────────────────────────────────────────────────────
TAG = "GINE_ImplicitH_Kekule_Multi_v4"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHAP_DIR = os.path.join(
    str(RESULTS_ROOT),
    f"results_{TAG}",
    "shap_results",
)
XLSX = os.path.join(SHAP_DIR, f"shap_values_oof_{TAG}.xlsx")

# ── Figure config ──────────────────────────────────────────────────────────────
FIG_W_CM      = 8.0
FIG_H_CM      = 16.0
LEFT_CM       = 3.6    # space for feature name labels
RIGHT_CM      = 1.0    # colorbar + padding
TOP_CM        = 0.6
BOTTOM_CM     = 2.8    # rotated FG labels
INTER_CM      = 0.7    # gap between (a) and (b)
DPI           = 300
CM2IN         = 1 / 2.54
LABEL_FS      = 6.5
TITLE_FS      = 8
ANNOT_FS      = 6.5
TOP_K         = 3      # annotate top-K per FG column

# ── Fonts ──────────────────────────────────────────────────────────────────────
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
plt.rcParams["ps.fonttype"]  = 42

# ── Feature rename map ─────────────────────────────────────────────────────────
_RENAME = {
    "net_hammett_sigma":          "net Hammett σ",
    "reactive_site_sigma_op":     "Σσ (ortho+para)",
    "n_nitrogen":                 "N atom count",
    "most_neg_charge":            "most neg. charge",
    "global_max_fukui":           "max. Fukui f⁻",
    "TPSA":                       "TPSA",
    "HOMO_eV":                    "HOMO energy",
    "n_aliphatic_CC":             "aliphatic C=C",
    "n_aromatic_rings":           "aromatic rings",
    "Group":                      "group (periodic table)",
    "Period":                     "period (periodic table)",
    "Electronegativity":          "electronegativity",
    "Covalent Radius":            "covalent radius",
    "Valence e-":                 "valence e⁻",
    "Ionization Energy":          "ionization energy",
    "Electron Affinity":          "electron affinity",
    "Density":                    "density",
    "Atomic Mass":                "atomic mass",
    "Atomic Volume":              "atomic volume",
    "Gasteiger Charge":           "Gasteiger charge",
    "Hybridization":              "hybridization",
    "Formal Charge":              "formal charge",
    "Is Aromatic":                "aromatic atom",
    "Lone Pair Count":            "lone pairs",
    "Fukui f-":                   "Fukui f⁻ (atom)",
    "Bond Order (norm)":          "bond order",
    "Is Conjugated":              "conjugated bond",
    "Ring Size (norm)":           "ring size",
    "E/Z Flag":                   "E/Z config.",
}

_FG_RENAME = {
    "Heteroaromatic":               "Heteroaromatics",
    "Electron-rich Heteroaromatic": "Heteroaromatics",  # legacy label
    "Phenol/Phenoxide":             "Phenol/Phenoxide",
    "Phenol + Arylamine":           "Phenol+Arylamine",
    "Others":                       "Others",
    "Non-reactive":                 "Others",           # legacy label
    "Arylamine":                    "Arylamine",
    "Alkylamine":                   "Alkylamine",
    "Alkene":                       "Alkene",
    "Aliphatic S":                  "Aliphatic S",
    "Aryl Ether":                   "Aryl Ether",
}

EXCLUDE_FG = {"Phenol + Arylamine"}   # n=1, excluded

# Tunable physicochemical descriptors for which a direction arrow (▲/▼/○) is
# chemically meaningful. Everything else (elemental constants, structural counts,
# TPSA, aromatic-atom flag) gets a plain * — magnitude only — because its value
# encodes identity/composition rather than an adjustable reactivity property.
MECH_FEATURES = {
    # node / edge
    "Gasteiger Charge", "Formal Charge", "Fukui f-", "Lone Pair Count",
    "Hybridization", "ortho_sigma", "meta_sigma", "para_sigma",
    "Bond Order (norm)", "Is Conjugated", "Ring Size (norm)", "E/Z Flag",
    # tabular (counts n_* and TPSA stay proxy)
    "HOMO_eV", "net_hammett_sigma", "reactive_site_sigma_op",
    "global_max_fukui", "most_neg_charge",
}
DIR_THR = 0.2

# Fixed column (FG cohort) order shared by the Single and Multi heatmaps
# (decreasing median kO3 reactivity; matches the Fig 3 dataset table).
COHORT_COL_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Alkylamine", "Aliphatic S",
    "Alkene", "Heteroaromatic", "Aryl Ether", "Others",
]


def _rn(names):
    return [_RENAME.get(n, n) for n in names]


# ── Load SHAP data ─────────────────────────────────────────────────────────────
print(f"Reading: {XLSX}")
tab_shap_df  = pd.read_excel(XLSX, sheet_name="Tabular_SHAP")
node_shap_df = pd.read_excel(XLSX, sheet_name="Node_SHAP")
edge_shap_df = pd.read_excel(XLSX, sheet_name="Edge_SHAP")

tab_shap_cols  = [c for c in tab_shap_df.columns  if c.startswith("tab_SHAP_")]
node_shap_cols = [c for c in node_shap_df.columns if c.startswith("node_SHAP_")]
edge_shap_cols = [c for c in edge_shap_df.columns if c.startswith("edge_SHAP_")]

# Feature values (for direction: sign of corr(feature value, SHAP) per cohort)
tab_fv_df  = pd.read_excel(XLSX, sheet_name="Tab_FeatVal")
node_fv_df = pd.read_excel(XLSX, sheet_name="Node_FeatVal")
edge_fv_df = pd.read_excel(XLSX, sheet_name="Edge_FeatVal")
tab_fv_cols  = [f"tab_fv_{c[len('tab_SHAP_'):]}"   for c in tab_shap_cols]
node_fv_cols = [f"node_fv_{c[len('node_SHAP_'):]}" for c in node_shap_cols]
edge_fv_cols = [f"edge_fv_{c[len('edge_SHAP_'):]}" for c in edge_shap_cols]

fg_col = tab_shap_df["FG_class"]
all_fgs = sorted(fg_col.unique())
fg_groups = [g for g in all_fgs if g not in EXCLUDE_FG]
print(f"FG groups ({len(fg_groups)}): {fg_groups}")
for g in fg_groups:
    print(f"  {g}: n={( fg_col==g).sum()}")

# ── Build mean |SHAP| matrices ────────────────────────────────────────────────
def build_matrix(shap_df, cols, fg_col_series, groups):
    """Returns (n_features × n_groups) matrix of mean(|SHAP|) per compound."""
    return np.array([
        [shap_df.loc[fg_col_series == g, col].abs().mean() for g in groups]
        for col in cols
    ], dtype=np.float32)

def global_rank_order(shap_df, cols, ascending=False):
    """Row order by global mean |SHAP| across all compounds."""
    global_means = np.array([shap_df[col].abs().mean() for col in cols])
    return list(np.argsort(global_means) if ascending else np.argsort(global_means)[::-1])

def build_dir_matrix(shap_df, fv_df, shap_cols, fv_cols, fg_col_series, groups, min_n=3):
    """Per (feature, FG group): sign of corr(feature value, SHAP).
    Positive -> higher value pushes log k up (faster). NaN if too few / no variance."""
    out = np.full((len(shap_cols), len(groups)), np.nan, dtype=np.float32)
    for ci, (sc, fc) in enumerate(zip(shap_cols, fv_cols)):
        for gi, g in enumerate(groups):
            m = (fg_col_series == g).values
            s = shap_df.loc[m, sc].values.astype(float)
            f = fv_df.loc[m, fc].values.astype(float)
            if len(s) >= min_n and s.std() > 1e-9 and f.std() > 1e-9:
                out[ci, gi] = np.corrcoef(f, s)[0, 1]
    return out

tab_mat   = build_matrix(tab_shap_df,  tab_shap_cols,  fg_col,                    fg_groups)
node_mat  = build_matrix(node_shap_df, node_shap_cols, node_shap_df["FG_class"],  fg_groups)
edge_mat  = build_matrix(edge_shap_df, edge_shap_cols, edge_shap_df["FG_class"],  fg_groups)
graph_mat = np.vstack([node_mat, edge_mat])

graph_shap_cols = node_shap_cols + edge_shap_cols

tab_orig    = [c[len("tab_SHAP_"):] for c in tab_shap_cols]
graph_orig  = [c[len("node_SHAP_"):] if c.startswith("node_") else c[len("edge_SHAP_"):]
               for c in graph_shap_cols]
tab_names   = _rn(tab_orig)
graph_names = _rn(graph_orig)
tab_mech    = [n in MECH_FEATURES for n in tab_orig]
graph_mech  = [n in MECH_FEATURES for n in graph_orig]
fg_labels   = [_FG_RENAME.get(g, g) for g in fg_groups]

tab_dir  = build_dir_matrix(tab_shap_df,  tab_fv_df,  tab_shap_cols,  tab_fv_cols,
                            fg_col, fg_groups)
node_dir = build_dir_matrix(node_shap_df, node_fv_df, node_shap_cols, node_fv_cols,
                            node_shap_df["FG_class"], fg_groups)
edge_dir = build_dir_matrix(edge_shap_df, edge_fv_df, edge_shap_cols, edge_fv_cols,
                            edge_shap_df["FG_class"], fg_groups)
graph_dir = np.vstack([node_dir, edge_dir])

print(f"Tab matrix:   {tab_mat.shape}  (features × FG groups)")
print(f"Graph matrix: {graph_mat.shape}")

# ── Ordering ───────────────────────────────────────────────────────────────────
# Rows: global mean |SHAP| descending (most important at top)
tab_row_order   = global_rank_order(tab_shap_df,  tab_shap_cols)
# Graph: global mean |SHAP| per feature (node and edge DFs share same compound rows)
node_global = np.array([node_shap_df[col].abs().mean() for col in node_shap_cols])
edge_global = np.array([edge_shap_df[col].abs().mean() for col in edge_shap_cols])
graph_global = np.concatenate([node_global, edge_global])
graph_row_order = list(np.argsort(graph_global)[::-1])

# Columns: Ward clustering on combined mean|SHAP| matrix (shared between panels)
def _cluster_order(mat):
    if mat.shape[0] <= 1:
        return list(range(mat.shape[0]))
    Z = linkage(mat, method="ward", metric="euclidean")
    return dendrogram(Z, no_plot=True)["leaves"]

col_order = [fg_groups.index(c) for c in COHORT_COL_ORDER if c in fg_groups]
col_order += [i for i in range(len(fg_groups)) if i not in col_order]

# Apply ordering
tab_mat_ord   = tab_mat[np.ix_(tab_row_order,   col_order)]
graph_mat_ord = graph_mat[np.ix_(graph_row_order, col_order)]
tab_dir_ord   = tab_dir[np.ix_(tab_row_order,   col_order)]
graph_dir_ord = graph_dir[np.ix_(graph_row_order, col_order)]
tab_names_ord   = [tab_names[i]   for i in tab_row_order]
graph_names_ord = [graph_names[i] for i in graph_row_order]
tab_mech_ord    = [tab_mech[i]    for i in tab_row_order]
graph_mech_ord  = [graph_mech[i]  for i in graph_row_order]
fg_labels_ord   = [fg_labels[i]   for i in col_order]

# ── Color scale ────────────────────────────────────────────────────────────────
vmax = max(tab_mat.max(), graph_mat.max())
vmax = np.ceil(vmax * 10) / 10
norm = plt.Normalize(vmin=0, vmax=vmax)
cmap = plt.cm.YlOrRd

# ── Top-K annotation mask (pre-ordering) ──────────────────────────────────────
def topk_mask(mat_ord, k):
    """Bool mask: True for top-k |value| entries per column."""
    mask = np.zeros(mat_ord.shape, dtype=bool)
    for j in range(mat_ord.shape[1]):
        top_rows = np.argsort(np.abs(mat_ord[:, j]))[-k:]
        mask[top_rows, j] = True
    return mask

tab_topk   = topk_mask(tab_mat_ord,   TOP_K)
graph_topk = topk_mask(graph_mat_ord, TOP_K)

# ── Figure layout ──────────────────────────────────────────────────────────────
n_tab   = len(tab_names_ord)
n_graph = len(graph_names_ord)
n_fg    = len(fg_labels_ord)

fig_w = FIG_W_CM * CM2IN
fig_h = FIG_H_CM * CM2IN
fig   = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)

left   = LEFT_CM   / FIG_W_CM
right  = 1 - RIGHT_CM  / FIG_W_CM
top    = 1 - TOP_CM    / FIG_H_CM
bottom = BOTTOM_CM / FIG_H_CM
inter  = INTER_CM  / FIG_H_CM

heatmap_h_total = top - bottom - inter
h_tab   = heatmap_h_total * n_tab   / (n_tab + n_graph)
h_graph = heatmap_h_total * n_graph / (n_tab + n_graph)

# Panel (a): tabular  — top portion
ax_a = fig.add_axes([left, top - h_tab, right - left, h_tab])
# Panel (b): graph    — bottom portion
ax_b = fig.add_axes([left, bottom,       right - left, h_graph])
# Colorbar axis — vertically centered across both panels (a) and (b)
cbar_mid    = bottom + (top - bottom) * 0.65  # shifted toward panel (a)
cbar_height = (top - bottom) * 0.55         # spans ~55% of total heatmap height
cbar_ax = fig.add_axes([right + 0.01, cbar_mid - cbar_height / 2,
                         0.025, cbar_height])

# ── Draw heatmap helper ────────────────────────────────────────────────────────
def draw_heatmap(ax, mat, row_names, topk_mask, show_xticklabels=False,
                 xtick_position="bottom", panel_label="", edge_row_indices=None,
                 dir_mat=None, mech_mask=None, dir_thr=DIR_THR):
    n_row, n_col = mat.shape
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm,
                   interpolation="nearest")

    # Grid lines
    ax.set_xticks(np.arange(-0.5, n_col, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_row, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    # Row labels (edge features in grey)
    ax.set_yticks(range(n_row))
    ax.set_yticklabels(row_names, fontsize=LABEL_FS, ha="right")
    ax.tick_params(axis="y", length=0, pad=2)
    if edge_row_indices is not None:
        edge_set = set(edge_row_indices)
        for tick, i in zip(ax.get_yticklabels(), range(n_row)):
            tick.set_color("#888888" if i in edge_set else "black")

    # Column labels
    ax.set_xticks(range(n_col))
    if show_xticklabels:
        if xtick_position == "top":
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()
            ax.set_xticklabels(fg_labels_ord, fontsize=LABEL_FS,
                               rotation=45, ha="left", rotation_mode="anchor")
        else:
            ax.set_xticklabels(fg_labels_ord, fontsize=LABEL_FS,
                               rotation=45, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0, pad=2)

    # Top-K annotation: direction (▲/▼/○) on tunable descriptors, * on proxies
    for i in range(n_row):
        for j in range(n_col):
            if topk_mask[i, j]:
                is_mech = True if mech_mask is None else bool(mech_mask[i])
                d = dir_mat[i, j] if dir_mat is not None else np.nan
                if not is_mech:
                    glyph = "*"
                elif not np.isnan(d) and d >= dir_thr:
                    glyph = "▲"
                elif not np.isnan(d) and d <= -dir_thr:
                    glyph = "▼"
                else:
                    glyph = "○"
                ax.text(j, i, glyph, ha="center", va="center",
                        fontsize=ANNOT_FS, color="white" if mat[i, j] > vmax * 0.55 else "black",
                        fontweight="bold")

    # Panel label
    if panel_label:
        ax.text(-0.01, 1.02, panel_label, transform=ax.transAxes,
                fontsize=TITLE_FS, fontweight="bold", va="bottom", ha="right")

    # Spine
    for sp in ax.spines.values():
        sp.set_visible(False)

    return im

# Edge rows in graph panel: positions after applying graph_row_order
n_node = len(node_shap_cols)
edge_positions = [rank for rank, orig_i in enumerate(graph_row_order) if orig_i >= n_node]

im = draw_heatmap(ax_a, tab_mat_ord,   tab_names_ord,   tab_topk,
                  show_xticklabels=True, xtick_position="top", panel_label="(a)",
                  dir_mat=tab_dir_ord, mech_mask=tab_mech_ord)
draw_heatmap(ax_b, graph_mat_ord, graph_names_ord, graph_topk,
             show_xticklabels=False, panel_label="(b)",
             edge_row_indices=edge_positions,
             dir_mat=graph_dir_ord, mech_mask=graph_mech_ord)

# ── Colorbar ───────────────────────────────────────────────────────────────────
cbar = fig.colorbar(im, cax=cbar_ax, extend="neither")
cbar.set_label("mean |SHAP|\n(log k units)", fontsize=LABEL_FS, labelpad=3)
cbar_ticks = np.arange(0, vmax + 0.01, 0.2)
cbar.set_ticks(cbar_ticks)
cbar.set_ticklabels([f"{t:.1f}" for t in cbar_ticks])
cbar.ax.tick_params(labelsize=LABEL_FS - 0.5, length=2)

# Section titles
ax_a.set_title("Tabular features", fontsize=TITLE_FS, fontweight="bold",
               loc="left", pad=4)
ax_b.set_title("Node + Edge features", fontsize=TITLE_FS, fontweight="bold",
               loc="left", pad=4)

# Top-K legend note — directly under the heatmap, left-aligned with its cells
fig.text(left, bottom - 0.012,
         f"top {TOP_K} |SHAP| per FG group\n"
         "▲ / ▼ higher value → faster / slower\n"
         "○ no clear trend\n"
         "* identity descriptor (magnitude only)",
         fontsize=LABEL_FS - 0.5, ha="left", va="top", color="#444444")

# ── Save ───────────────────────────────────────────────────────────────────────
out_png = os.path.join(SHAP_DIR, f"shap_heatmap_FG_{TAG}.png")
out_pdf = os.path.join(SHAP_DIR, f"shap_heatmap_FG_{TAG}.pdf")
fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
