"""
SHAP × FG heatmap for GINE ImplicitH_Kekule Single v4.

Single models do not have tabular descriptors, so node and edge features are
combined into one feature matrix:
  node + edge features × FG groups

Edge feature labels are grey.

Inputs:
    shap_results/shap_values_oof_GINE_ImplicitH_Kekule_Single_v4.xlsx

Outputs:
    shap_results/shap_heatmap_FG_GINE_ImplicitH_Kekule_Single_v4.png
    shap_results/shap_heatmap_FG_GINE_ImplicitH_Kekule_Single_v4.pdf
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
_sys.path.insert(0, str(model_dir("GINE_ImplicitH_Kekule_Single_v4")))  # mol_features_GINE_ImplicitH_Kekule_Single_v4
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
from scipy.cluster.hierarchy import dendrogram, linkage


TAG = "GINE_ImplicitH_Kekule_Single_v4"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHAP_DIR = os.path.join(str(RESULTS_ROOT), f"results_{TAG}", "shap_results")
XLSX = os.path.join(SHAP_DIR, f"shap_values_oof_{TAG}.xlsx")

FIG_W_CM = 8.0
FIG_H_CM = 16.0
LEFT_CM = 3.8
RIGHT_CM = 1.0
TOP_CM = 0.6
BOTTOM_CM = 2.8
DPI = 300
CM2IN = 1 / 2.54
LABEL_FS = 6.5
TITLE_FS = 8
ANNOT_FS = 6.5
TOP_K = 3

for _p in [
    "/mnt/c/Windows/Fonts/arial.ttf",
    "/mnt/c/Windows/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
]:
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        _b = _p.replace("arial.ttf", "arialbd.ttf").replace("Arial.ttf", "Arialbd.ttf")
        if os.path.exists(_b):
            fm.fontManager.addfont(_b)
        break
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

_RENAME = {
    "Group": "group (periodic table)",
    "Period": "period (periodic table)",
    "Electronegativity": "electronegativity",
    "Covalent Radius": "covalent radius",
    "Valence e-": "valence e⁻",
    "Ionization Energy": "ionization energy",
    "Electron Affinity": "electron affinity",
    "Density": "density",
    "Atomic Mass": "atomic mass",
    "Atomic Volume": "atomic volume",
    "Gasteiger Charge": "Gasteiger charge",
    "Hybridization": "hybridization",
    "Formal Charge": "formal charge",
    "Is Aromatic": "aromatic atom",
    "Lone Pair Count": "lone pairs",
    "Fukui f-": "Fukui f⁻ (atom)",
    "ortho_sigma": "ortho σ",
    "meta_sigma": "meta σ",
    "para_sigma": "para σ",
    "Bond Order (norm)": "bond order",
    "Is Conjugated": "conjugated bond",
    "Ring Size (norm)": "ring size",
    "E/Z Flag": "E/Z config.",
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

EXCLUDE_FG = {"Phenol + Arylamine"}

# Tunable physicochemical descriptors for which a direction arrow is chemically
# meaningful. Elemental/identity descriptors (electron affinity, atomic volume,
# aromatic-atom flag, electronegativity, etc.) are intentionally excluded: their
# "value" encodes atom identity/composition rather than an adjustable property,
# so a higher->faster arrow would be misleading. Those cells show magnitude only.
MECH_FEATURES = {
    "Gasteiger Charge",
    "Formal Charge",
    "Fukui f-",
    "Lone Pair Count",
    "Hybridization",
    "ortho_sigma",
    "meta_sigma",
    "para_sigma",
    "Bond Order (norm)",
    "Is Conjugated",
    "Ring Size (norm)",
    "E/Z Flag",
}

# Fixed column (FG cohort) order shared by the Single and Multi heatmaps
# (decreasing median kO3 reactivity; matches the Fig 3 dataset table).
COHORT_COL_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Alkylamine", "Aliphatic S",
    "Alkene", "Heteroaromatic", "Aryl Ether", "Others",
]


def _rn(names):
    return [_RENAME.get(n, n) for n in names]


def _check_input():
    if not os.path.exists(XLSX):
        raise FileNotFoundError(
            f"Missing SHAP workbook: {XLSX}\n"
            "Run/create the Single v4 SHAP OOF analysis first, then rerun this script."
        )


def _fg_col(df, sheet_name):
    if "FG_class" not in df.columns:
        raise KeyError(f"Missing FG_class column in sheet {sheet_name} of {XLSX}")
    return df["FG_class"]


def build_matrix(shap_df, cols, fg_col_series, groups):
    return np.array(
        [
            [shap_df.loc[fg_col_series == g, col].abs().mean() for g in groups]
            for col in cols
        ],
        dtype=np.float32,
    )


def build_dir_matrix(shap_df, fv_df, shap_cols, fv_cols, fg_col_series, groups, min_n=3):
    """Per (feature, FG group) direction = sign of corr(feature value, SHAP).

    Positive -> higher feature value pushes log k up (faster); negative -> slower.
    NaN where the cohort is too small or feature/SHAP has no variance.
    """
    out = np.full((len(shap_cols), len(groups)), np.nan, dtype=np.float32)
    for ci, (sc, fc) in enumerate(zip(shap_cols, fv_cols)):
        for gi, g in enumerate(groups):
            mask = (fg_col_series == g).values
            s = shap_df.loc[mask, sc].values.astype(float)
            f = fv_df.loc[mask, fc].values.astype(float)
            if len(s) >= min_n and s.std() > 1e-9 and f.std() > 1e-9:
                out[ci, gi] = np.corrcoef(f, s)[0, 1]
    return out


def global_rank_order(shap_df, cols, ascending=False):
    global_means = np.array([shap_df[col].abs().mean() for col in cols])
    return list(np.argsort(global_means) if ascending else np.argsort(global_means)[::-1])


def _cluster_order(mat):
    if mat.shape[0] <= 1:
        return list(range(mat.shape[0]))
    z = linkage(mat, method="ward", metric="euclidean")
    return dendrogram(z, no_plot=True)["leaves"]


def topk_mask(mat_ord, k):
    mask = np.zeros(mat_ord.shape, dtype=bool)
    for j in range(mat_ord.shape[1]):
        top_rows = np.argsort(np.abs(mat_ord[:, j]))[-k:]
        mask[top_rows, j] = True
    return mask


def draw_heatmap(ax, mat, row_names, topk, fg_labels_ord, cmap, norm, vmax, show_xticklabels=False,
                 xtick_position="bottom", panel_label="", edge_row_indices=None,
                 dir_mat=None, dir_thr=0.2, mech_mask=None):
    n_row, n_col = mat.shape
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    ax.set_xticks(np.arange(-0.5, n_col, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_row, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    ax.set_yticks(range(n_row))
    ax.set_yticklabels(row_names, fontsize=LABEL_FS, ha="right")
    ax.tick_params(axis="y", length=0, pad=2)
    if edge_row_indices is not None:
        edge_set = set(edge_row_indices)
        for tick, i in zip(ax.get_yticklabels(), range(n_row)):
            tick.set_color("#888888" if i in edge_set else "black")

    ax.set_xticks(range(n_col))
    if show_xticklabels:
        if xtick_position == "top":
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()
            ax.set_xticklabels(
                fg_labels_ord,
                fontsize=LABEL_FS,
                rotation=45,
                ha="left",
                rotation_mode="anchor",
            )
        else:
            ax.set_xticklabels(
                fg_labels_ord,
                fontsize=LABEL_FS,
                rotation=45,
                ha="right",
                rotation_mode="anchor",
            )
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0, pad=2)

    for i in range(n_row):
        for j in range(n_col):
            if topk[i, j]:
                is_mech = True if mech_mask is None else bool(mech_mask[i])
                d = dir_mat[i, j] if dir_mat is not None else np.nan
                if not is_mech:
                    glyph = "*"        # * elemental/identity descriptor (magnitude only)
                elif not np.isnan(d) and d >= dir_thr:
                    glyph = "▲"        # ▲ higher value -> faster
                elif not np.isnan(d) and d <= -dir_thr:
                    glyph = "▼"        # ▼ higher value -> slower
                else:
                    glyph = "○"        # ○ no clear monotonic trend
                ax.text(
                    j,
                    i,
                    glyph,
                    ha="center",
                    va="center",
                    fontsize=ANNOT_FS,
                    color="white" if mat[i, j] > vmax * 0.55 else "black",
                    fontweight="bold",
                )

    if panel_label:
        ax.text(
            -0.01,
            1.02,
            panel_label,
            transform=ax.transAxes,
            fontsize=TITLE_FS,
            fontweight="bold",
            va="bottom",
            ha="right",
        )

    for sp in ax.spines.values():
        sp.set_visible(False)

    return im


def main():
    _check_input()
    print(f"Reading: {XLSX}")

    node_shap_df = pd.read_excel(XLSX, sheet_name="Node_SHAP")
    edge_shap_df = pd.read_excel(XLSX, sheet_name="Edge_SHAP")
    node_fv_df = pd.read_excel(XLSX, sheet_name="Node_FeatVal")
    edge_fv_df = pd.read_excel(XLSX, sheet_name="Edge_FeatVal")

    node_shap_cols = [c for c in node_shap_df.columns if c.startswith("node_SHAP_")]
    edge_shap_cols = [c for c in edge_shap_df.columns if c.startswith("edge_SHAP_")]
    node_fv_cols = [f"node_fv_{c[len('node_SHAP_'):]}" for c in node_shap_cols]
    edge_fv_cols = [f"edge_fv_{c[len('edge_SHAP_'):]}" for c in edge_shap_cols]

    node_fg = _fg_col(node_shap_df, "Node_SHAP")
    edge_fg = _fg_col(edge_shap_df, "Edge_SHAP")
    all_fgs = sorted(node_fg.unique())
    fg_groups = [g for g in all_fgs if g not in EXCLUDE_FG]
    print(f"FG groups ({len(fg_groups)}): {fg_groups}")
    for g in fg_groups:
        print(f"  {g}: n={(node_fg == g).sum()}")

    node_mat = build_matrix(node_shap_df, node_shap_cols, node_fg, fg_groups)
    edge_mat = build_matrix(edge_shap_df, edge_shap_cols, edge_fg, fg_groups)

    node_dir = build_dir_matrix(node_shap_df, node_fv_df, node_shap_cols, node_fv_cols, node_fg, fg_groups)
    edge_dir = build_dir_matrix(edge_shap_df, edge_fv_df, edge_shap_cols, edge_fv_cols, edge_fg, fg_groups)

    node_orig = [c[len("node_SHAP_"):] for c in node_shap_cols]
    edge_orig = [c[len("edge_SHAP_"):] for c in edge_shap_cols]
    node_names = _rn(node_orig)
    edge_names = _rn(edge_orig)
    graph_mech = [n in MECH_FEATURES for n in (node_orig + edge_orig)]
    fg_labels = [_FG_RENAME.get(g, g) for g in fg_groups]

    print(f"Node matrix: {node_mat.shape}  (features × FG groups)")
    print(f"Edge matrix: {edge_mat.shape}")

    graph_mat = np.vstack([node_mat, edge_mat])
    graph_names = node_names + edge_names
    graph_global = np.concatenate(
        [
            np.array([node_shap_df[col].abs().mean() for col in node_shap_cols]),
            np.array([edge_shap_df[col].abs().mean() for col in edge_shap_cols]),
        ]
    )
    graph_row_order = list(np.argsort(graph_global)[::-1])
    col_order = [fg_groups.index(c) for c in COHORT_COL_ORDER if c in fg_groups]
    col_order += [i for i in range(len(fg_groups)) if i not in col_order]

    graph_dir = np.vstack([node_dir, edge_dir])
    graph_mat_ord = graph_mat[np.ix_(graph_row_order, col_order)]
    graph_dir_ord = graph_dir[np.ix_(graph_row_order, col_order)]
    graph_mech_ord = [graph_mech[i] for i in graph_row_order]
    graph_names_ord = [graph_names[i] for i in graph_row_order]
    fg_labels_ord = [fg_labels[i] for i in col_order]
    edge_row_positions = [
        rank for rank, original_i in enumerate(graph_row_order)
        if original_i >= len(node_shap_cols)
    ]

    vmax = graph_mat.max()
    vmax = np.ceil(vmax * 10) / 10
    norm = plt.Normalize(vmin=0, vmax=vmax)
    cmap = plt.cm.YlOrRd

    graph_topk = topk_mask(graph_mat_ord, TOP_K)

    fig_w = FIG_W_CM * CM2IN
    fig_h = FIG_H_CM * CM2IN
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)

    left = LEFT_CM / FIG_W_CM
    right = 1 - RIGHT_CM / FIG_W_CM
    top = 1 - TOP_CM / FIG_H_CM
    bottom = BOTTOM_CM / FIG_H_CM

    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    cbar_mid = bottom + (top - bottom) * 0.65
    cbar_height = (top - bottom) * 0.55
    cbar_ax = fig.add_axes([right + 0.01, cbar_mid - cbar_height / 2, 0.025, cbar_height])

    im = draw_heatmap(
        ax,
        graph_mat_ord,
        graph_names_ord,
        graph_topk,
        fg_labels_ord,
        cmap,
        norm,
        vmax,
        show_xticklabels=True,
        xtick_position="top",
        edge_row_indices=edge_row_positions,
        dir_mat=graph_dir_ord,
        mech_mask=graph_mech_ord,
    )

    cbar = fig.colorbar(im, cax=cbar_ax, extend="neither")
    cbar.set_label("mean |SHAP|\n(log k units)", fontsize=LABEL_FS, labelpad=3)
    cbar_ticks = np.arange(0, vmax + 0.01, 0.2)
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([f"{t:.1f}" for t in cbar_ticks])
    cbar.ax.tick_params(labelsize=LABEL_FS - 0.5, length=2)

    ax.set_title("Node + Edge features", fontsize=TITLE_FS, fontweight="bold", loc="left", pad=4)

    # Top-K legend note — directly under the heatmap, left-aligned with its cells
    fig.text(
        left,
        bottom - 0.012,
        f"top {TOP_K} |SHAP| per FG group\n"
        "▲ / ▼ higher value → faster / slower\n"
        "○ no clear trend\n"
        "* identity descriptor (magnitude only)",
        fontsize=LABEL_FS - 0.5,
        ha="left",
        va="top",
        color="#444444",
    )

    out_png = os.path.join(SHAP_DIR, f"shap_heatmap_FG_{TAG}.png")
    out_pdf = os.path.join(SHAP_DIR, f"shap_heatmap_FG_{TAG}.pdf")
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
