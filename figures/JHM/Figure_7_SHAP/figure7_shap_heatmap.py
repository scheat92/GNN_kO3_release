"""
figure7_shap_heatmap.py  (JHM Figure 7)
=======================================
Mean |SHAP| by functional-group cohort, multi-modal vs single-modal GINE.

JHM version of figures/Figure_SHAP_by_cohort/Figure8_SHAP_heatmap_Multi_Single.py: layout, per-cell
computation, glyph rules and colour map unchanged; only the data source and output path changed.
Data: revisions/parent_grouped/JHM_rerun/shap_cohorts/results/shap_values_oof_GINE_{full,graph}.xlsx
(413 species; per species the mean over its 12 held-out models, early-stopping budget).

    (a) Multi-modal  – tabular features      (left, top)
    (b) Multi-modal  – node + edge features  (left, bottom)
    (c) Single-modal – node + edge features  (right, row-aligned with (b))

Merges the two standalone heatmaps
    explain/GINE_ImplicitH_Kekule_Multi_v4/shap_heatmap_FG_GINE_ImplicitH_Kekule_Multi_v4.py
    explain/GINE_ImplicitH_Kekule_Single_v4/shap_heatmap_FG_GINE_ImplicitH_Kekule_Single_v4.py
and reuses their per-cell computation unchanged (mean |SHAP| per cohort,
direction = sign of corr(feature value, SHAP), top-3 per cohort column).
What changes for the combined layout:

- (b) and (c) share ONE row order so each feature sits on the same row in both
  panels and can be read straight across; the row labels on the left serve both.
  Rows are ranked by global mean |SHAP| averaged over the two models
  (ROW_ORDER_BY below), so neither model's ranking is privileged.
- All three panels share ONE colour scale, so a colour means the same
  attribution magnitude in the multi-modal and single-modal panels.
- Top-3 markers are still computed within each panel's own columns, exactly as
  in the standalone figures.

The script asserts that both workbooks have the same compounds, cohorts and
node/edge features in the same order before aligning rows.

Output (next to this script):
    figure7_shap_heatmap.png / .pdf
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib
matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = next(p for p in BASE_DIR.parents if (p / "revisions").is_dir())
SHAP_DIR = ROOT_DIR / "revisions/parent_grouped/JHM_rerun/shap_cohorts/results"
MULTI_XLSX = SHAP_DIR / "shap_values_oof_GINE_full.xlsx"
SINGLE_XLSX = SHAP_DIR / "shap_values_oof_GINE_graph.xlsx"
OUT_STEM = BASE_DIR / "figure7_shap_heatmap"
# JHM_TUNED=1: SHAP of the nested-tuned GINE models (nested_tuning/results/shap)
if os.environ.get("JHM_TUNED") == "1":
    SHAP_DIR = ROOT_DIR / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/shap"
    MULTI_XLSX = SHAP_DIR / "shap_values_oof_GINE_full.xlsx"
    SINGLE_XLSX = SHAP_DIR / "shap_values_oof_GINE_graph.xlsx"
    OUT_STEM = BASE_DIR / "figure7_shap_heatmap_tuned"

# ── Figure config ──────────────────────────────────────────────────────────────
# Cell size matches the standalone figures (8 cols in 3.4 cm; 32 rows in 11.9 cm)
CELL_W_CM = 0.425
CELL_H_CM = 0.372
LEFT_CM = 3.6        # row labels
TOP_CM = 2.3         # (a) title + rotated cohort labels
INTER_CM = 0.75      # gap between (a) and (b)/(c); holds the (b)/(c) titles
GAP_X_CM = 0.75      # gap between (b) and (c)
RIGHT_CM = 0.3
BOTTOM_CM = 1.8      # rotated cohort labels under (b)/(c)
CBAR_H_CM = 0.2      # horizontal colour bar in the legend block
DPI = 600
CM2IN = 1 / 2.54
LABEL_FS = 6.5
TITLE_FS = 8
ANNOT_FS = 6.5
TOP_K = 3
DIR_THR = 0.2
ROW_ORDER_BY = "mean"   # "mean" of both models | "multi" | "single"

COLOR_MULTI = "#4C72B0"    # same blue/orange as the other multi- vs single-modal figures
COLOR_SINGLE = "#DD8452"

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
plt.rcParams["ps.fonttype"] = 42

# ── Labels (union of the two standalone rename maps; σ spelled out uniformly) ──
_RENAME = {
    "net_hammett_sigma":      "net Hammett σ",
    "reactive_site_sigma_op": "Σσ (ortho+para)",
    "n_nitrogen":             "N atom count",
    "most_neg_charge":        "most neg. charge",
    "global_max_fukui":       "max. Fukui f⁻",
    "TPSA":                   "TPSA",
    "HOMO_eV":                "HOMO energy",
    "n_aliphatic_CC":         "aliphatic C=C",
    "n_aromatic_rings":       "aromatic rings",
    "Group":                  "group (periodic table)",
    "Period":                 "period (periodic table)",
    "Electronegativity":      "electronegativity",
    "Covalent Radius":        "covalent radius",
    "Valence e-":             "valence e⁻",
    "Ionization Energy":      "ionization energy",
    "Electron Affinity":      "electron affinity",
    "Density":                "density",
    "Atomic Mass":            "atomic mass",
    "Atomic Volume":          "atomic volume",
    "Gasteiger Charge":       "Gasteiger charge",
    "Hybridization":          "hybridization",
    "Formal Charge":          "formal charge",
    "Is Aromatic":            "aromatic atom",
    "Lone Pair Count":        "lone pairs",
    "Fukui f-":               "Fukui f⁻ (atom)",
    "ortho_sigma":            "ortho σ",
    "meta_sigma":             "meta σ",
    "para_sigma":             "para σ",
    "Bond Order (norm)":      "bond order",
    "Is Conjugated":          "conjugated bond",
    "Ring Size (norm)":       "ring size",
    "E/Z Flag":               "E/Z config.",
}

_FG_RENAME = {
    "Heteroaromatic":               "Heteroaromatics",
    "Electron-rich Heteroaromatic": "Heteroaromatics",  # legacy label
    "Phenol + Arylamine":           "Phenol+Arylamine",
    "Non-reactive":                 "Others",           # legacy label
}

EXCLUDE_FG = {"Phenol + Arylamine"}   # n=1, excluded

# Tunable descriptors that get a direction glyph (▲/▼/○); everything else is
# identity/composition and gets * (magnitude only). Same sets as the standalones.
MECH_FEATURES = {
    "Gasteiger Charge", "Formal Charge", "Fukui f-", "Lone Pair Count",
    "Hybridization", "ortho_sigma", "meta_sigma", "para_sigma",
    "Bond Order (norm)", "Is Conjugated", "Ring Size (norm)", "E/Z Flag",
    "HOMO_eV", "net_hammett_sigma", "reactive_site_sigma_op",
    "global_max_fukui", "most_neg_charge",
}

# Fixed cohort column order (decreasing median kO3; matches the Fig 3 table)
COHORT_COL_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Alkylamine", "Aliphatic S",
    "Alkene", "Heteroaromatic", "Aryl Ether", "Others",
]


def _rn(names):
    return [_RENAME.get(n, n) for n in names]


# ── Per-cell computation (identical to the standalone scripts) ────────────────
def build_matrix(shap_df, cols, fg_col_series, groups):
    """(n_features × n_groups) matrix of mean |SHAP| per compound."""
    return np.array([
        [shap_df.loc[fg_col_series == g, col].abs().mean() for g in groups]
        for col in cols
    ], dtype=np.float32)


def build_dir_matrix(shap_df, fv_df, shap_cols, fv_cols, fg_col_series, groups, min_n=3):
    """Per (feature, group): corr(feature value, SHAP). NaN if too few / no variance."""
    out = np.full((len(shap_cols), len(groups)), np.nan, dtype=np.float32)
    for ci, (sc, fc) in enumerate(zip(shap_cols, fv_cols)):
        for gi, g in enumerate(groups):
            m = (fg_col_series == g).values
            s = shap_df.loc[m, sc].values.astype(float)
            f = fv_df.loc[m, fc].values.astype(float)
            if len(s) >= min_n and s.std() > 1e-9 and f.std() > 1e-9:
                out[ci, gi] = np.corrcoef(f, s)[0, 1]
    return out


def topk_mask(mat_ord, k):
    """True for the top-k entries of each column."""
    mask = np.zeros(mat_ord.shape, dtype=bool)
    for j in range(mat_ord.shape[1]):
        mask[np.argsort(np.abs(mat_ord[:, j]))[-k:], j] = True
    return mask


def load_block(xlsx, kind, fg_groups):
    """kind in {'tab', 'node', 'edge'} -> dict of matrix, direction, names, global."""
    sheet = {"tab": "Tabular", "node": "Node", "edge": "Edge"}[kind]
    fv_sheet = {"tab": "Tab", "node": "Node", "edge": "Edge"}[kind]
    shap_df = pd.read_excel(xlsx, sheet_name=f"{sheet}_SHAP")
    fv_df = pd.read_excel(xlsx, sheet_name=f"{fv_sheet}_FeatVal")
    prefix = f"{kind}_SHAP_"
    shap_cols = [c for c in shap_df.columns if c.startswith(prefix)]
    orig = [c[len(prefix):] for c in shap_cols]
    fv_cols = [f"{kind}_fv_{o}" for o in orig]
    fg = shap_df["FG_class"]
    return {
        "mat": build_matrix(shap_df, shap_cols, fg, fg_groups),
        "dir": build_dir_matrix(shap_df, fv_df, shap_cols, fv_cols, fg, fg_groups),
        "orig": orig,
        "global": np.array([shap_df[c].abs().mean() for c in shap_cols]),
        "sample_idx": shap_df["SampleIdx"].to_numpy() if "SampleIdx" in shap_df else None,
        "fg": fg.to_numpy(),
    }


# ── Load ───────────────────────────────────────────────────────────────────────
print(f"Multi : {MULTI_XLSX.relative_to(ROOT_DIR)}")
print(f"Single: {SINGLE_XLSX.relative_to(ROOT_DIR)}")

_fg_all = pd.read_excel(MULTI_XLSX, sheet_name="Node_SHAP")["FG_class"]
fg_groups = [g for g in sorted(_fg_all.unique()) if g not in EXCLUDE_FG]
col_order = [fg_groups.index(c) for c in COHORT_COL_ORDER if c in fg_groups]
col_order += [i for i in range(len(fg_groups)) if i not in col_order]
fg_labels_ord = [_FG_RENAME.get(fg_groups[i], fg_groups[i]) for i in col_order]

multi = {k: load_block(MULTI_XLSX, k, fg_groups) for k in ("tab", "node", "edge")}
single = {k: load_block(SINGLE_XLSX, k, fg_groups) for k in ("node", "edge")}

# Row alignment of (b) and (c) is only valid if both models describe the same
# compounds, cohorts and features in the same order.
for k in ("node", "edge"):
    if multi[k]["orig"] != single[k]["orig"]:
        raise ValueError(f"{k} feature lists differ between Multi and Single")
    if not np.array_equal(multi[k]["fg"], single[k]["fg"]):
        raise ValueError(f"{k} FG_class assignments differ between Multi and Single")
    if multi[k]["sample_idx"] is not None and not np.array_equal(
            multi[k]["sample_idx"], single[k]["sample_idx"]):
        raise ValueError(f"{k} SampleIdx order differs between Multi and Single")
print("Alignment verified: same compounds, cohorts and node/edge features in both models")


def stack_graph(model):
    return {
        "mat": np.vstack([model["node"]["mat"], model["edge"]["mat"]]),
        "dir": np.vstack([model["node"]["dir"], model["edge"]["dir"]]),
        "global": np.concatenate([model["node"]["global"], model["edge"]["global"]]),
    }


g_multi, g_single = stack_graph(multi), stack_graph(single)
graph_orig = multi["node"]["orig"] + multi["edge"]["orig"]
n_node = len(multi["node"]["orig"])

# ── Ordering ───────────────────────────────────────────────────────────────────
tab_row_order = list(np.argsort(multi["tab"]["global"])[::-1])

rank_key = {
    "mean": (g_multi["global"] + g_single["global"]) / 2,
    "multi": g_multi["global"],
    "single": g_single["global"],
}[ROW_ORDER_BY]
graph_row_order = list(np.argsort(rank_key)[::-1])
edge_rows = [r for r, i in enumerate(graph_row_order) if i >= n_node]


def ordered(mat, rows):
    return mat[np.ix_(rows, col_order)]


panels = {
    "a": {
        "mat": ordered(multi["tab"]["mat"], tab_row_order),
        "dir": ordered(multi["tab"]["dir"], tab_row_order),
        "names": [_rn(multi["tab"]["orig"])[i] for i in tab_row_order],
        "mech": [multi["tab"]["orig"][i] in MECH_FEATURES for i in tab_row_order],
    },
    "b": {
        "mat": ordered(g_multi["mat"], graph_row_order),
        "dir": ordered(g_multi["dir"], graph_row_order),
    },
    "c": {
        "mat": ordered(g_single["mat"], graph_row_order),
        "dir": ordered(g_single["dir"], graph_row_order),
    },
}
graph_names = [_rn(graph_orig)[i] for i in graph_row_order]
graph_mech = [graph_orig[i] in MECH_FEATURES for i in graph_row_order]
for key in ("b", "c"):
    panels[key]["names"] = graph_names
    panels[key]["mech"] = graph_mech
for p in panels.values():
    p["topk"] = topk_mask(p["mat"], TOP_K)

# One colour scale for all three panels
vmax = max(p["mat"].max() for p in panels.values())
vmax = np.ceil(vmax * 10) / 10
norm = plt.Normalize(vmin=0, vmax=vmax)
cmap = plt.cm.YlOrRd

for key, p in panels.items():
    print(f"  ({key}) {p['mat'].shape}  max={p['mat'].max():.3f}")
print(f"Shared colour scale: 0 – {vmax:.1f}")


# ── Drawing ────────────────────────────────────────────────────────────────────
def draw_heatmap(ax, p, xlabels, show_yticklabels, edge_row_indices=None):
    """xlabels: 'top', 'bottom' or None (rotated cohort labels)."""
    mat = p["mat"]
    n_row, n_col = mat.shape
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    ax.set_xticks(np.arange(-0.5, n_col, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_row, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    ax.set_yticks(range(n_row))
    if show_yticklabels:
        ax.set_yticklabels(p["names"], fontsize=LABEL_FS, ha="right")
        if edge_row_indices is not None:
            edge_set = set(edge_row_indices)
            for tick, i in zip(ax.get_yticklabels(), range(n_row)):
                tick.set_color("#888888" if i in edge_set else "black")
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=2)

    ax.set_xticks(range(n_col))
    if xlabels == "top":
        ax.xaxis.tick_top()
        ax.set_xticklabels(fg_labels_ord, fontsize=LABEL_FS, rotation=45,
                           ha="left", rotation_mode="anchor")
    elif xlabels == "bottom":
        ax.set_xticklabels(fg_labels_ord, fontsize=LABEL_FS, rotation=45,
                           ha="right", rotation_mode="anchor")
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0, pad=2)

    for i in range(n_row):
        for j in range(n_col):
            if not p["topk"][i, j]:
                continue
            d = p["dir"][i, j]
            if not p["mech"][i]:
                glyph = "*"
            elif not np.isnan(d) and d >= DIR_THR:
                glyph = "▲"
            elif not np.isnan(d) and d <= -DIR_THR:
                glyph = "▼"
            else:
                glyph = "○"
            ax.text(j, i, glyph, ha="center", va="center", fontsize=ANNOT_FS,
                    color="white" if mat[i, j] > vmax * 0.55 else "black",
                    fontweight="bold")

    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


n_tab = panels["a"]["mat"].shape[0]
n_graph = panels["b"]["mat"].shape[0]
n_col = panels["a"]["mat"].shape[1]

hm_w = n_col * CELL_W_CM
h_tab = n_tab * CELL_H_CM
h_graph = n_graph * CELL_H_CM

fig_w_cm = LEFT_CM + hm_w + GAP_X_CM + hm_w + RIGHT_CM
fig_h_cm = TOP_CM + h_tab + INTER_CM + h_graph + BOTTOM_CM
fig = plt.figure(figsize=(fig_w_cm * CM2IN, fig_h_cm * CM2IN), dpi=DPI)


def fx(x_cm):
    return x_cm / fig_w_cm


def fy(y_cm):
    """y measured down from the figure top, in cm -> figure fraction."""
    return 1 - y_cm / fig_h_cm


def add_axes_cm(x, y_top, w, h):
    return fig.add_axes([fx(x), fy(y_top + h), w / fig_w_cm, h / fig_h_cm])


x_left = LEFT_CM
x_right = LEFT_CM + hm_w + GAP_X_CM
y_a = TOP_CM
y_bc = TOP_CM + h_tab + INTER_CM

ax_a = add_axes_cm(x_left, y_a, hm_w, h_tab)
ax_b = add_axes_cm(x_left, y_bc, hm_w, h_graph)
ax_c = add_axes_cm(x_right, y_bc, hm_w, h_graph)

im = draw_heatmap(ax_a, panels["a"], xlabels="top", show_yticklabels=True)
draw_heatmap(ax_b, panels["b"], xlabels="bottom", show_yticklabels=True,
             edge_row_indices=edge_rows)
draw_heatmap(ax_c, panels["c"], xlabels="bottom", show_yticklabels=False)

# Titles: (a) above its rotated cohort labels; (b) and (c) on one shared line
TITLE_LIFT_A_CM = 1.55
TITLE_LIFT_BC_CM = 0.12
titles = [
    (x_left,  y_a - TITLE_LIFT_A_CM,   "(a)", "Multi-modal",  "tabular",     COLOR_MULTI),
    (x_left,  y_bc - TITLE_LIFT_BC_CM, "(b)", "Multi-modal",  "node + edge", COLOR_MULTI),
    (x_right, y_bc - TITLE_LIFT_BC_CM, "(c)", "Single-modal", "node + edge", COLOR_SINGLE),
]
renderer = fig.canvas.get_renderer()
for x_cm, y_cm, label, model, part, color in titles:
    kw = dict(fontsize=TITLE_FS, fontweight="bold", va="bottom")
    fig.text(fx(x_cm) - 0.004, fy(y_cm), label, ha="right", **kw)
    t = fig.text(fx(x_cm), fy(y_cm), model, ha="left", color=color, **kw)
    x_end = t.get_window_extent(renderer).x1 / fig.bbox.width
    fig.text(x_end, fy(y_cm), f" · {part}", ha="left", **kw)

# Legend block in the free space right of (a): colour bar, then the glyph key
cb_x, cb_w = x_right, hm_w
cb_y = y_a + 0.35
cbar_ax = add_axes_cm(cb_x, cb_y, cb_w, CBAR_H_CM)
cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", extend="neither")
cbar_ticks = np.arange(0, vmax + 0.01, 0.4)
cbar.set_ticks(cbar_ticks)
cbar.set_ticklabels([f"{t:.1f}" for t in cbar_ticks])
cbar.ax.tick_params(labelsize=LABEL_FS - 0.5, length=2, pad=1.5)
cbar.outline.set_linewidth(0.6)
fig.text(fx(cb_x), fy(cb_y - 0.08), "mean |SHAP| (log k units)",
         fontsize=LABEL_FS, ha="left", va="bottom")

fig.text(fx(cb_x), fy(cb_y + CBAR_H_CM + 0.75),
         f"top {TOP_K} |SHAP| per FG group (per panel)\n"
         "▲ / ▼ higher value → faster / slower\n"
         "○ no clear trend\n"
         "* identity descriptor (magnitude only)\n"
         "grey row labels: edge (bond) features",
         fontsize=LABEL_FS - 0.5, ha="left", va="top", color="#444444",
         linespacing=1.35)

for ext in ("png", "pdf"):
    out = OUT_STEM.with_suffix(f".{ext}")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {out.relative_to(ROOT_DIR)}")
plt.close(fig)
