"""
Applicability-domain view of the dataset (data/FullDataset_ready_v4.xlsx).

(a) Chemical-space map: 2D t-SNE embedding of the pairwise ECFP4 Tanimoto
    DISTANCE matrix (1 - Tanimoto), one point per species, coloured by the
    target log k(O3). Shows how the dataset covers chemical space.
(b) Nearest-neighbour Tanimoto similarity: for each species, its maximum
    Tanimoto similarity to any other species (leave-one-out). The distribution
    quantifies how densely the chemical space is sampled (applicability domain).

Fingerprint: Morgan / ECFP4 (radius 2, 2048 bits). t-SNE seeded for reproducibility.
"""
# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from sklearn.manifold import TSNE

RDLogger.DisableLog("rdApp.*")

ROOT = str(REPO_ROOT)
FULL = str(FULLDATASET_V4_XLSX)
OUT = os.path.dirname(os.path.abspath(__file__))

CM = 1 / 2.54
DPI = 600
LABEL_FS, TICK_FS, PANEL_FS = 9, 8, 11
SEED = 42

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf"):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        break
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# --- fingerprints ------------------------------------------------------------
df = pd.read_excel(FULL)
fps, logk, kept = [], [], 0
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(str(r["SMILES"]))
    if m is None:
        continue
    fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    logk.append(float(r["logk"]))
    kept += 1
logk = np.asarray(logk)
n = len(fps)
print(f"parsed {n}/{len(df)} species (ECFP4, 2048 bit)")

# --- pairwise Tanimoto similarity + distance --------------------------------
S = np.ones((n, n), dtype=np.float64)
for i in range(n):
    S[i, :] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
D = 1.0 - S
np.fill_diagonal(D, 0.0)

# nearest-neighbour similarity (leave-one-out max)
S_noself = S.copy()
np.fill_diagonal(S_noself, -1.0)
nn_sim = S_noself.max(axis=1)

# 2D embedding of the Tanimoto distance matrix
emb = TSNE(n_components=2, metric="precomputed", init="random",
           perplexity=30, random_state=SEED).fit_transform(D)

# --- figure ------------------------------------------------------------------
fig = plt.figure(figsize=(16.5 * CM, 7.0 * CM), dpi=DPI)
gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.30,
                       left=0.02, right=0.965, top=0.93, bottom=0.155)

# (a) chemical-space map
axa = fig.add_subplot(gs[0])
vmin, vmax = np.percentile(logk, [2, 98])
sc = axa.scatter(emb[:, 0], emb[:, 1], c=logk, cmap=cm.viridis, vmin=vmin, vmax=vmax,
                 s=16, alpha=0.85, linewidths=0.2, edgecolors="white")
axa.set_xlabel("t-SNE 1", fontsize=LABEL_FS)
axa.set_ylabel("t-SNE 2", fontsize=LABEL_FS)
axa.set_xticks([]); axa.set_yticks([])
for sp in axa.spines.values():
    sp.set_linewidth(0.6)
cbar = fig.colorbar(sc, ax=axa, fraction=0.046, pad=0.03)
cbar.set_label("log $k_\\mathrm{O_3}$ (M$^{-1}$ s$^{-1}$)", fontsize=LABEL_FS)
cbar.ax.tick_params(labelsize=TICK_FS)

# (b) nearest-neighbour Tanimoto similarity distribution
axb = fig.add_subplot(gs[1])
bins = np.arange(0, 1.0001, 0.05)
axb.hist(nn_sim, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.4)
med = float(np.median(nn_sim))
axb.axvline(med, color="#C44E52", lw=1.0, ls="--")
axb.text(med - 0.02, axb.get_ylim()[1] * 0.96, f"median {med:.2f}",
         color="#C44E52", fontsize=8, va="top", ha="right")
axb.set_xlabel("Nearest-neighbour Tanimoto similarity", fontsize=LABEL_FS)
axb.set_ylabel("Number of species", fontsize=LABEL_FS)
axb.set_xlim(0, 1)
axb.tick_params(labelsize=TICK_FS)
for sp in axb.spines.values():
    sp.set_linewidth(0.6)

for ax, tag in ((axa, "(a)"), (axb, "(b)")):
    ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-6, 6),
                textcoords="offset points", fontsize=PANEL_FS, fontweight="bold",
                va="bottom", ha="left")

png = os.path.join(OUT, "figure_applicability_domain_tanimoto.png")
pdf = os.path.join(OUT, "figure_applicability_domain_tanimoto.pdf")
fig.savefig(png, dpi=DPI, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)
print(f"NN Tanimoto similarity: median={med:.3f} mean={nn_sim.mean():.3f} "
      f"min={nn_sim.min():.3f} | frac<0.4={np.mean(nn_sim < 0.4):.2%}")
print(f"Saved: {png}")
print(f"Saved: {pdf}")
