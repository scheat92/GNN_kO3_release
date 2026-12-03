"""
prediction_figure_GINE_ImplicitH_delocalized_Multi_v4.py
=========================================================
Three-panel prediction performance figure for
GINE_ImplicitH_delocalized_Multi_v4.

  (a) Best fold scatter - Train vs Test
  (b) OOF ensemble scatter - all compounds (Weighted OOF)
  (c) Violin - Test R2 distribution across 30 folds

Figure: 18 x 7 cm, width ratio 4:4:2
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
import argparse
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
from sklearn.metrics import r2_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(str(RESULTS_ROOT), "results_GINE_ImplicitH_delocalized_Multi_v4")
FG_DIR = os.path.join(str(RESULTS_ROOT), "results_GINE_ImplicitH_delocalized_Multi_v4_FGs")
SUMMARY_XL = os.path.join(RES_DIR, "GINE_ImplicitH_delocalized_Multi_v4_Results_Summary.xlsx")
PRED_XL = os.path.join(RES_DIR, "GINE_ImplicitH_delocalized_Multi_v4_Results_Prediction.xlsx")
ENS_XL = os.path.join(FG_DIR, "CrossValidation_Ensemble_Predictions.xlsx")
OUT_DIR = RES_DIR

MODEL_TAG = "GINE_ImplicitH_delocalized_Multi_v4"

# Figure config
FIG_W_CM = 18.0
FIG_H_CM = 7.0
DPI = 300
CM2IN = 1 / 2.54
LABEL_FS = 9
TICK_FS = 8
ANNOT_FS = 7.5
PANEL_FS = 10

C_TRAIN = "#A8C8E8"
C_TEST = "#2171B5"
C_OOF = "#1A7340"
C_VIOLIN_FACE = "#FFBABA"
C_VIOLIN_EDGE = "#555555"
C_FOLD_DOT = "#6B3A3A"

SCATTER_TICKS = [-2, 0, 2, 4, 6, 8, 10]
VIOLIN_YMIN = 0.6
JITTER_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description=f"Build prediction figure for {MODEL_TAG}.")
    parser.add_argument(
        "--best-repeat",
        type=int,
        default=None,
        help="Repeat index for panel (a). Defaults to the fold with max Test_R2.",
    )
    parser.add_argument(
        "--best-fold",
        type=int,
        default=None,
        help="Fold index for panel (a). Defaults to the fold with max Test_R2.",
    )
    return parser.parse_args()


def setup_fonts():
    for font_path in [
        "/mnt/c/Windows/Fonts/arial.ttf",
        "/mnt/c/Windows/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
    ]:
        if os.path.exists(font_path):
            fm.fontManager.addfont(font_path)
            bold_path = font_path.replace("arial.ttf", "arialbd.ttf").replace("Arial.ttf", "Arialbd.ttf")
            if os.path.exists(bold_path):
                fm.fontManager.addfont(bold_path)
            break
    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def choose_best_fold(summ_df, best_repeat=None, best_fold=None):
    if best_repeat is not None or best_fold is not None:
        if best_repeat is None or best_fold is None:
            raise ValueError("--best-repeat and --best-fold must be supplied together.")
        mask = (summ_df["Repeat"] == best_repeat) & (summ_df["Fold"] == best_fold)
        if not mask.any():
            raise ValueError(f"Requested R{best_repeat}F{best_fold} was not found in summary.")
        row = summ_df.loc[mask].iloc[0]
    else:
        row = summ_df.loc[summ_df["Test_R2"].idxmax()]
    return int(row["Repeat"]), int(row["Fold"])


def fmt_scatter(ax, diag, vmin, vmax):
    ax.plot(diag, diag, "k--", lw=0.8, zorder=0)
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xticks(SCATTER_TICKS)
    ax.set_yticks(SCATTER_TICKS)
    ax.set_xlabel("Observed log $k_{\\mathrm{O_3}}$", fontsize=LABEL_FS)
    ax.set_ylabel("Predicted log $k_{\\mathrm{O_3}}$", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


def main():
    args = parse_args()
    setup_fonts()

    summ_df = pd.read_excel(SUMMARY_XL)
    pred_df = pd.read_excel(PRED_XL)
    ens_df = pd.read_excel(ENS_XL, sheet_name="SamplePredictions")

    best_r, best_f = choose_best_fold(summ_df, args.best_repeat, args.best_fold)

    best_mask = (pred_df["Repeat"] == best_r) & (pred_df["Fold"] == best_f)
    train_df = pred_df[best_mask & (pred_df["Dataset"] == "Train")]
    test_df = pred_df[best_mask & (pred_df["Dataset"] == "Test")]
    if train_df.empty or test_df.empty:
        raise RuntimeError(f"No train/test prediction rows found for R{best_r}F{best_f}.")

    train_r2 = r2_score(train_df["Observed"], train_df["Predicted"])
    test_r2 = r2_score(test_df["Observed"], test_df["Predicted"])
    train_rmse = rmse(train_df["Observed"], train_df["Predicted"])
    test_rmse = rmse(test_df["Observed"], test_df["Predicted"])

    obs_oof = ens_df["Observed"].values
    pred_oof = ens_df["WeightedOOF6Repeat_Pred"].values
    oof_r2 = r2_score(obs_oof, pred_oof)
    oof_rmse = rmse(obs_oof, pred_oof)

    all_r2 = summ_df["Test_R2"].values

    print(
        f"Best fold R{best_r}F{best_f} - Train R2={train_r2:.3f} RMSE={train_rmse:.3f} | "
        f"Test R2={test_r2:.3f} RMSE={test_rmse:.3f}"
    )
    print(f"OOF ensemble - R2={oof_r2:.3f}, RMSE={oof_rmse:.3f}")
    print(
        f"Fold R2 - mean={all_r2.mean():.3f}, median={np.median(all_r2):.3f}, "
        f"min={all_r2.min():.3f}, max={all_r2.max():.3f}"
    )

    all_vals = np.concatenate(
        [
            train_df["Observed"],
            train_df["Predicted"],
            test_df["Observed"],
            test_df["Predicted"],
            obs_oof,
            pred_oof,
        ]
    )
    pad = (all_vals.max() - all_vals.min()) * 0.04
    vmin = all_vals.min() - pad
    vmax = all_vals.max() + pad
    diag = [vmin, vmax]

    fig = plt.figure(figsize=(FIG_W_CM * CM2IN, FIG_H_CM * CM2IN), dpi=DPI)
    gs = gridspec.GridSpec(
        1,
        3,
        width_ratios=[4, 4, 2],
        wspace=0.42,
        left=0.07,
        right=0.97,
        top=0.91,
        bottom=0.17,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    ax_a.scatter(
        train_df["Observed"],
        train_df["Predicted"],
        s=10,
        alpha=0.55,
        color=C_TRAIN,
        linewidths=0,
        label=f"Train (n={len(train_df)})",
    )
    ax_a.scatter(
        test_df["Observed"],
        test_df["Predicted"],
        s=14,
        alpha=0.85,
        color=C_TEST,
        linewidths=0,
        label=f"Test (n={len(test_df)})",
    )
    fmt_scatter(ax_a, diag, vmin, vmax)
    ax_a.legend(
        fontsize=ANNOT_FS - 0.5,
        frameon=False,
        loc="lower right",
        markerscale=1.2,
        handletextpad=0.3,
    )

    ax_b.scatter(obs_oof, pred_oof, s=10, alpha=0.60, color=C_OOF, linewidths=0)
    fmt_scatter(ax_b, diag, vmin, vmax)

    parts = ax_c.violinplot(all_r2, positions=[0], widths=0.72, showmedians=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor(C_VIOLIN_FACE)
        pc.set_edgecolor(C_VIOLIN_EDGE)
        pc.set_linewidth(0.7)
        pc.set_alpha(0.75)

    q25, q50, q75 = np.percentile(all_r2, [25, 50, 75])
    rng = np.random.default_rng(JITTER_SEED)
    visible_r2 = all_r2[all_r2 >= VIOLIN_YMIN]
    jitter_x = rng.uniform(-0.11, 0.11, size=len(visible_r2))
    ax_c.scatter(
        jitter_x,
        visible_r2,
        s=12,
        color=C_FOLD_DOT,
        alpha=0.42,
        linewidths=0,
        zorder=3,
    )
    ax_c.vlines(0, all_r2.min(), all_r2.max(), color="#333333", lw=0.8, zorder=3)
    ax_c.vlines(0, q25, q75, color="#333333", lw=3.5, zorder=4)
    ax_c.scatter([0], [q50], color="white", s=22, zorder=5, linewidths=0)

    ax_c.set_xticks([])
    ax_c.set_ylabel("Test $R^2$", fontsize=LABEL_FS)
    ax_c.tick_params(labelsize=TICK_FS)
    ax_c.set_xlim(-0.5, 0.5)
    ax_c.set_ylim(VIOLIN_YMIN, min(1.0, all_r2.max() + 0.05))
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)

    for ax, label in [(ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")]:
        ax.text(
            -0.20,
            1.04,
            label,
            transform=ax.transAxes,
            fontsize=PANEL_FS,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    out_png = os.path.join(OUT_DIR, f"prediction_figure_{MODEL_TAG}.png")
    out_pdf = os.path.join(OUT_DIR, f"prediction_figure_{MODEL_TAG}.pdf")
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
