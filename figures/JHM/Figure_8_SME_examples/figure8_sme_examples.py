"""JHM Figure 8: SME of the single-modal GINE for six example contaminants, one per cohort.

Redraws the hand-made Figure 8 from the held-out SME results of Figure 6
(revisions/parent_grouped/JHM_rerun/sme_cohorts). For each compound:
    log k_obs   observed log kO3
    log k_pred  mean of the six held-out GINE_graph predictions (one per repeat, each the
                mean of seeds 17 and 53) = the points of Figure 5a
    SME         intact - masked prediction, mean over the 12 held-out GINE_graph models
                (6 repeats x 2 seeds); the cohort moiety with the largest SME is highlighted
Structures are the dataset SDF records (hydrogens removed, 2D coordinates from RDKit CoordGen).

Also writes figure8_values.csv (what is plotted) and figure8_candidates.csv (for every species of
the six cohorts: its top cohort moiety, SME, prediction and error), to help choose examples.

usage: python figure8_sme_examples.py [--original | row_id ...]
       six row_ids in panel order (default: DEFAULT_ROWS); --original draws the compounds of the
       hand-drawn Figure 8 to figure8_sme_examples_original.{png,pdf} / figure8_values_original.csv
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "revisions").is_dir())
RERUN = REPO / "revisions/parent_grouped/JHM_rerun"
SME = RERUN / "sme_cohorts/results/sme_fragment_means.csv"
PRED = RERUN / "architecture_comparison/early_stopping/summary/mean_of_six_predictions_es.csv"
OUT_STEM = HERE / "figure8_sme_examples"
VALUES_STEM, CANDIDATES_CSV = "figure8_values", "figure8_candidates.csv"
# JHM_TUNED=1: SME and predictions of the nested-tuned GINE models
if os.environ.get("JHM_TUNED") == "1":
    SME = RERUN / "nested_tuning/results/sme/sme_fragment_means.csv"
    PRED = RERUN / "nested_tuning/results/figure_data/mean_of_six_predictions_es.csv"
    OUT_STEM = HERE / "figure8_sme_examples_tuned"
    VALUES_STEM, CANDIDATES_CSV = "figure8_values_tuned", "figure8_candidates_tuned.csv"

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import io

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

FONT = next((p for p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf")
             if os.path.exists(p)), None)
for _p in (FONT, "/mnt/c/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arialbd.ttf"):
    if _p and os.path.exists(_p):
        fm.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

MODEL = "GINE_graph"
# Panel order: one compound per cohort, chosen among species with a small held-out error
# (|Δ| <= 0.68) and a clearly positive top-moiety SME (see figure8_candidates.csv).
# (row 328 "Simvastatin" was not used: its dataset SMILES is a steroid ester, not simvastatin.)
DEFAULT_ROWS = [1, 45, 169, 177, 44, 381]
# Nested-tuned models (JHM_TUNED=1): the same rule applied to their SME and predictions excludes four of
# the rows above (17a-EE2 |err| 1.22, diclofenac SME 0.00, atenolol |err| 0.82, THT |err| 1.03), so the
# tuned figure uses six micropollutants that meet it (see figure8_candidates_tuned.csv).
TUNED_ROWS = [64, 289, 151, 177, 44, 39]
# Compounds of the original, hand-drawn Figure 8 (--original).
ORIGINAL_ROWS = [1, 45, 169, 20, 182, 364]
COHORTS = ["Phenol/Phenoxide", "Arylamine", "Alkylamine", "Aryl Ether", "Alkene", "Aliphatic S"]
TITLE = {"Phenol/Phenoxide": "Phenol", "Arylamine": "Arylamine", "Alkylamine": "Alkylamine",
         "Aryl Ether": "Aryl ether", "Alkene": "Alkene", "Aliphatic S": "Aliphatic S"}
NAME = {1: "17α-Ethynylestradiol", 45: "Diclofenac (anion)", 169: "Atenolol", 20: "Gemfibrozil",
        182: "Carbamazepine", 364: "Aldicarb", 177: "Bezafibrate", 44: "β-Cyclocitral",
        381: "Tetrahydrothiophene"}
HL = (0.86, 0.27, 0.27, 0.75)          # highlight, translucent red as in the original
RED = "#d62020"
PX = 900                               # canvas per structure (pixels)
BOND_PX = 52                           # fixed bond length -> same scale in every panel
MIN_W, MIN_H = 420, 260                # minimum cropped canvas (pixels)


def minus(x, fmt="{:+.2f}"):
    return fmt.format(x).replace("-", "\u2212")


def load_table():
    w = pd.read_csv(SME)
    w = w[~w.whole_molecule]
    p = pd.read_csv(PRED).query("model == @MODEL").set_index("row_id").predicted
    top = w.sort_values(MODEL, ascending=False).groupby("row_id").head(1).copy()
    top["predicted"] = top.row_id.map(p)
    top["error"] = top.predicted - top.logk
    top = top.rename(columns={MODEL: "sme"})
    cols = ["row_id", "record_id", "compound", "parent_id", "cohort", "logk", "predicted", "error",
            "fg_name", "atoms", "sme"]
    return top[cols].sort_values(["cohort", "sme"], ascending=[True, False])


def structures(rows):
    sys.path.insert(0, str(RERUN / "sme_cohorts"))
    import sme_cohorts as SM            # SDF resolution of the SME run (imports torch; slow)
    m = SM.NC.read_manifest(0)
    paths = SM.sdf_paths(m[m.row_id.isin(rows)])
    return {r: Chem.MolFromMolBlock(paths[r].read_bytes().decode("latin-1"), removeHs=True,
                                    sanitize=True) for r in rows}


def draw(mol, atoms):
    mol = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]
    d = rdMolDraw2D.MolDraw2DCairo(PX, PX)
    o = d.drawOptions()
    if FONT:
        o.fontFile = FONT
    o.fixedBondLength = BOND_PX
    o.bondLineWidth = 2
    o.minFontSize = 26
    o.maxFontSize = 26
    o.padding = 0.08
    o.atomHighlightsAreCircles = True
    o.fillHighlights = True
    o.highlightRadius = 0.42
    o.highlightBondWidthMultiplier = 14
    d.DrawMolecule(mol, highlightAtoms=list(atoms), highlightAtomColors={a: HL for a in atoms},
                   highlightBonds=bonds, highlightBondColors={b: HL for b in bonds},
                   highlightAtomRadii={a: 0.42 for a in atoms})
    d.FinishDrawing()
    xy = np.array([[d.GetDrawCoords(i).x, d.GetDrawCoords(i).y] for i in range(mol.GetNumAtoms())])
    img = plt.imread(io.BytesIO(d.GetDrawingText()), format="png")
    pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    ink = np.vstack([xy] + [xy[i] + t * (xy[j] - xy[i]) for i, j in pairs
                            for t in np.linspace(0.1, 0.9, 5)[:, None]])
    return img, xy, ink


def crop(img, xy, ink, pad=25):
    """Trim white margins; return the image and the atom/ink coordinates in the trimmed frame."""
    rows_ = np.flatnonzero((img[..., :3].min(axis=2) < 0.97).any(axis=1))
    inkc = np.flatnonzero((img[..., :3].min(axis=2) < 0.97).any(axis=0))
    y0, y1 = max(rows_[0] - pad, 0), min(rows_[-1] + pad, img.shape[0])
    x0, x1 = max(inkc[0] - pad, 0), min(inkc[-1] + pad, img.shape[1])
    img, shift = img[y0:y1, x0:x1], np.array([x0, y0], float)
    # small molecules: pad to a minimum canvas so the SME label has room beside the structure
    ph, pw = max(0, MIN_H - img.shape[0]), max(0, MIN_W - img.shape[1])
    if ph or pw:
        img = np.pad(img, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), constant_values=1.0)
        shift -= [pw // 2, ph // 2]
    return img, xy - shift, ink - shift


def label_position(xy, ink, atoms, size, half_w, half_h):
    """Place the SME value next to the highlighted moiety, at the clearest nearby spot.

    Candidates lie on rings around the moiety centroid; each is scored by the smallest distance
    from the label box to any atom or bond point, minus a small penalty for moving away."""
    c = xy[list(atoms)].mean(axis=0)
    box = np.array([[dx, dy] for dx in np.linspace(-half_w, half_w, 7) for dy in (-half_h, 0, half_h)])
    best, best_score = c, -np.inf
    for r in np.arange(60, 260, 10):
        for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            p = c + r * np.array([np.cos(a), np.sin(a)])
            if not (half_w + 5 <= p[0] <= size[1] - half_w - 5 and half_h + 5 <= p[1] <= size[0] - half_h - 5):
                continue
            clear = np.min(np.linalg.norm((p + box)[:, None] - ink[None], axis=2))
            score = min(clear, 45) - 0.25 * r
            if score > best_score:
                best, best_score = p, score
    return best


def main():
    original = sys.argv[1:] == ["--original"]
    rows = ORIGINAL_ROWS if original else [int(a) for a in sys.argv[1:]] or (
        TUNED_ROWS if os.environ.get("JHM_TUNED") == "1" else DEFAULT_ROWS)
    suffix = "_original" if original else ""
    if len(rows) != 6:
        raise SystemExit("give six row_ids")
    table = load_table()
    table.round(4).to_csv(HERE / CANDIDATES_CSV, index=False)
    sel = table.set_index("row_id").loc[rows].reset_index()
    sel.round(4).to_csv(HERE / f"{VALUES_STEM}{suffix}.csv", index=False)
    mols = structures(rows)

    drawn = []
    for r in sel.itertuples():
        atoms = tuple(int(a) for a in r.atoms.split())
        drawn.append((*crop(*draw(mols[r.row_id], atoms)), atoms))

    # Layout in cm. All structures share one scale (fixed bond length), set by the widest one.
    W, cell = 17.5, 17.5 / 3
    title_h, line_h, n_lines = 0.62, 0.52, 4
    text_h = title_h + line_h * n_lines                 # title + name + three value lines
    gap_text, gap_row, margin = 0.15, 0.55, 0.15
    px_per_cm = max(d[0].shape[1] for d in drawn) / (cell * 0.97)
    half_w, half_h = 0.48 * px_per_cm, 0.17 * px_per_cm   # SME label box: ~0.95 x 0.32 cm at 9.5 pt
    placed = []
    for img, xy, ink, atoms in drawn:
        lx, ly = label_position(xy, ink, atoms, img.shape, half_w, half_h)
        dark = np.flatnonzero((img[..., :3].min(axis=2) < 0.97).any(axis=1))
        c0, c1 = min(dark[0], ly - half_h), max(dark[-1], ly + half_h)   # structure + label, px
        placed.append((lx, ly, c0 / px_per_cm, (c1 - c0) / px_per_cm))
    band = [max(p[3] for p in placed[k:k + 3]) for k in (0, 3)]
    H = margin + sum(text_h + gap_text + b for b in band) + gap_row + margin
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    for k, (r, (img, xy, ink, atoms), (lx, ly, c0, ch)) in enumerate(zip(sel.itertuples(), drawn, placed)):
        row, col = divmod(k, 3)
        top = margin + row * (text_h + gap_text + band[0] + gap_row)   # cm from the top
        cx = (col + 0.5) * cell / W
        fig.text(cx, 1 - top / H, TITLE[r.cohort], ha="center", va="top", fontsize=11,
                 fontweight="bold")
        lines = [NAME.get(r.row_id, r.compound),
                 rf"log $k_{{\rm obs}}$ = {r.logk:.2f}",
                 rf"log $k_{{\rm pred}}$ = {r.predicted:.2f}",
                 f"Δ = {minus(r.error)}"]
        for j, s in enumerate(lines):
            fig.text(cx, 1 - (top + title_h + j * line_h) / H, s, ha="center", va="top", fontsize=9)
        # structure + label sit in the row's band; smaller ones slightly above its middle
        w_cm, h_cm = img.shape[1] / px_per_cm, img.shape[0] / px_per_cm
        y_img = top + text_h + gap_text + (band[row] - ch) * 0.3 - c0
        ax = fig.add_axes([cx - w_cm / 2 / W, 1 - (y_img + h_cm) / H, w_cm / W, h_cm / H])
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.text(lx, ly, minus(r.sme), color=RED, fontsize=9.5, ha="center", va="center")
    print(f"figure {W:.1f} x {H:.1f} cm")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_STEM}{suffix}.{ext}", dpi=600)
    print(sel[["row_id", "compound", "cohort", "logk", "predicted", "error", "fg_name", "atoms",
               "sme"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
