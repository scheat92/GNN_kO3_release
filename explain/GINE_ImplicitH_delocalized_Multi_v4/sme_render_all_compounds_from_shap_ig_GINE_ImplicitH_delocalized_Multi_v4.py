"""
sme_render_all_compounds_from_shap_ig_GINE_ImplicitH_delocalized_Multi_v4.py
============================================================================
Render per-compound SME visualizations for SHAP/IG-derived SME outputs.

Inputs are produced by:
  sme_from_shap_ig_GINE_ImplicitH_delocalized_Multi_v4.py

Outputs, for each method:
  results_GINE_ImplicitH_delocalized_Multi_v4/sme_results/{method}/
    sme_fg_individual_all_compounds_GINE_ImplicitH_delocalized_Multi_v4_{method}_{mode}/
    sme_brics_individual_all_compounds_GINE_ImplicitH_delocalized_Multi_v4_{method}_{mode}/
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
import ast
import io
import os
import re
import warnings

warnings.filterwarnings("ignore")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_TAG = "GINE_ImplicitH_delocalized_Multi_v4"
RESULTS_DIR = os.path.join(str(RESULTS_ROOT), f"results_{MODEL_TAG}")
SME_DIR = os.path.join(RESULTS_DIR, "sme_results")
TOP_FG_BAR = 14


def parse_args():
    parser = argparse.ArgumentParser(description="Render all-compound SHAP/IG SME PNGs for v4.")
    parser.add_argument("--method", choices=["shap", "ig", "both", "true"], default="both")
    parser.add_argument("--mode", choices=["oof", "full"], default="oof")
    parser.add_argument(
        "--fg-rulebook",
        choices=["base", "enhanced"],
        default="base",
        help="Read original FG tables or enhanced-FG interpretation tables.",
    )
    parser.add_argument(
        "--render",
        choices=["fg", "brics", "both"],
        default="both",
        help="Render FG figures, BRICS figures, or both.",
    )
    parser.add_argument("--max-compounds", type=int, default=None, help="Optional smoke-test limit.")
    return parser.parse_args()


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")[:100]


def parse_atom_indices(value):
    if isinstance(value, list):
        return [int(x) for x in value]
    if isinstance(value, tuple):
        return [int(x) for x in value]
    if pd.isna(value):
        return []
    parsed = ast.literal_eval(str(value))
    return [int(x) for x in parsed]


def rulebook_suffix(fg_rulebook):
    return "" if fg_rulebook == "base" else "_enhanced_fg"


def method_sme_dir(method, fg_rulebook):
    method_dir = os.path.join(SME_DIR, method)
    if fg_rulebook != "base":
        method_dir = os.path.join(method_dir, f"{fg_rulebook}_fg")
    return method_dir


def load_tables(method, mode, fg_rulebook, render):
    method_dir = method_sme_dir(method, fg_rulebook)
    suffix = f"_{method}_{mode}{rulebook_suffix(fg_rulebook)}_{MODEL_TAG}.xlsx"
    fg_path = os.path.join(method_dir, f"sme_local_fg{suffix}")
    brics_path = os.path.join(method_dir, f"sme_local_brics{suffix}")
    if render in ["fg", "both"] and not os.path.exists(fg_path):
        raise FileNotFoundError(f"Missing FG SME file: {fg_path}")
    if render in ["brics", "both"] and not os.path.exists(brics_path):
        raise FileNotFoundError(f"Missing BRICS SME file: {brics_path}")
    fg_df = pd.read_excel(fg_path) if render in ["fg", "both"] else pd.DataFrame()
    need_brics_for_meta = render == "fg" and os.path.exists(brics_path)
    brics_df = (
        pd.read_excel(brics_path)
        if render in ["brics", "both"] or need_brics_for_meta
        else pd.DataFrame()
    )
    if not fg_df.empty:
        fg_df["ParsedAtomIndices"] = fg_df["AtomIndices"].apply(parse_atom_indices)
    if not brics_df.empty:
        brics_df["ParsedAtomIndices"] = brics_df["AtomIndices"].apply(parse_atom_indices)
    return fg_df, brics_df


def build_parent_mol(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass
    return mol


def extended_brics_fragmentize(mol):
    n_atoms_orig = mol.GetNumAtoms()
    extra_bonds_to_cut = set()
    ring_atoms = set()
    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms.update(ring)

    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.rdchem.BondType.SINGLE:
            continue
        if bond.IsInRing():
            continue
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (a1 in ring_atoms) != (a2 in ring_atoms):
            extra_bonds_to_cut.add(bond.GetIdx())

    fragmented_brics = BRICS.BreakBRICSBonds(mol)
    if extra_bonds_to_cut:
        try:
            fragmented_ext = Chem.FragmentOnBonds(mol, list(extra_bonds_to_cut), addDummies=False)
            fragments_ext = Chem.GetMolFrags(fragmented_ext, asMols=True, sanitizeFrags=False)
            fragments_brics = Chem.GetMolFrags(fragmented_brics, asMols=True, sanitizeFrags=True)
            if len(fragments_ext) > len(fragments_brics):
                fragmented = fragmented_ext
                fragments = fragments_ext
            else:
                fragmented = fragmented_brics
                fragments = fragments_brics
        except Exception:
            fragmented = fragmented_brics
            fragments = Chem.GetMolFrags(fragmented_brics, asMols=True, sanitizeFrags=True)
    else:
        fragmented = fragmented_brics
        fragments = Chem.GetMolFrags(fragmented_brics, asMols=True, sanitizeFrags=True)

    frag_atom_indices_raw = Chem.GetMolFrags(fragmented, asMols=False, sanitizeFrags=False)
    frag_atom_indices = [tuple(a for a in idxs if a < n_atoms_orig) for idxs in frag_atom_indices_raw]

    frag_smiles_list = []
    for frag in fragments:
        try:
            frag_smiles_list.append(Chem.MolToSmiles(frag))
        except Exception:
            frag_smiles_list.append("")

    atom_to_frag = {}
    for fi, atoms in enumerate(frag_atom_indices):
        for a in atoms:
            atom_to_frag[a] = fi

    cross_edges = set()
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f1 = atom_to_frag.get(a1)
        f2 = atom_to_frag.get(a2)
        if f1 is not None and f2 is not None and f1 != f2:
            cross_edges.add((min(f1, f2), max(f1, f2)))

    return frag_atom_indices, frag_smiles_list, sorted(cross_edges)


def build_render_fragment_mol(parent_mol, atom_indices):
    frag_atoms = [int(i) for i in atom_indices]
    frag_set = set(frag_atoms)
    rw = Chem.RWMol()
    idx_map = {}

    for old_idx in frag_atoms:
        atom = parent_mol.GetAtomWithIdx(old_idx)
        new_atom = Chem.Atom(atom.GetAtomicNum())
        new_atom.SetFormalCharge(atom.GetFormalCharge())
        new_atom.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
        new_atom.SetIsAromatic(atom.GetIsAromatic())
        new_atom.SetChiralTag(atom.GetChiralTag())
        new_atom.SetNoImplicit(atom.GetNoImplicit())
        new_atom.SetNumExplicitHs(atom.GetNumExplicitHs())
        idx_map[old_idx] = rw.AddAtom(new_atom)

    for bond in parent_mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a1 in frag_set and a2 in frag_set:
            rw.AddBond(idx_map[a1], idx_map[a2], bond.GetBondType())
            new_bond = rw.GetBondBetweenAtoms(idx_map[a1], idx_map[a2])
            if new_bond is not None:
                new_bond.SetIsAromatic(bond.GetIsAromatic())
                new_bond.SetStereo(bond.GetStereo())

    for old_idx in frag_atoms:
        atom = parent_mol.GetAtomWithIdx(old_idx)
        for nbr in atom.GetNeighbors():
            if nbr.GetIdx() in frag_set:
                continue
            dummy = Chem.Atom(0)
            dummy.SetNoImplicit(True)
            d_idx = rw.AddAtom(dummy)
            bond = parent_mol.GetBondBetweenAtoms(old_idx, nbr.GetIdx())
            rw.AddBond(idx_map[old_idx], d_idx, bond.GetBondType())
            new_bond = rw.GetBondBetweenAtoms(idx_map[old_idx], d_idx)
            if new_bond is not None:
                new_bond.SetIsAromatic(False)

    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return mol


def render_fragment_image(parent_mol, atom_indices, fallback_smiles="", size=280):
    mol = build_render_fragment_mol(parent_mol, atom_indices)
    if mol is None or mol.GetNumAtoms() == 0:
        if fallback_smiles:
            mol = Chem.MolFromSmiles(fallback_smiles)
        if mol is None:
            return None
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass
    drawer = rdMolDraw2D.MolDraw2DCairo(size, size)
    options = drawer.drawOptions()
    options.padding = 0.08
    options.bondLineWidth = 2
    options.minFontSize = 10
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    image = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    return np.asarray(image)


def render_molecule_image(mol, highlight_atoms=None, legend="", size=(420, 320), highlight_color=(0.83, 0.33, 0.33)):
    mol = Chem.Mol(mol)
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass
    width, height = size
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    options = drawer.drawOptions()
    options.padding = 0.08
    options.bondLineWidth = 2
    options.minFontSize = 10
    atom_cols = {}
    radius_map = {}
    if highlight_atoms:
        atom_cols = {int(a): highlight_color for a in highlight_atoms}
        radius_map = {int(a): 0.35 for a in highlight_atoms}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(atom_cols.keys()),
        highlightAtomColors=atom_cols,
        highlightAtomRadii=radius_map,
        legend=legend,
    )
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    return np.asarray(img)


def wrap_label(text, width=14):
    text = str(text or "")
    return "\n".join(text[i:i + width] for i in range(0, len(text), width))


def draw_brics_graph_panel(ax, parent_mol, frag_atom_indices, frag_smiles_list, cross_edges, score_by_atoms, method):
    graph = nx.Graph()
    scores = []
    for fi, atom_idxs in enumerate(frag_atom_indices):
        score = float(score_by_atoms.get(tuple(sorted(atom_idxs)), 0.0))
        graph.add_node(fi, score=score)
        scores.append(score)
    for a, b in cross_edges:
        graph.add_edge(a, b)

    if not graph.nodes:
        ax.axis("off")
        ax.set_title("No BRICS fragments", fontsize=10)
        return

    if len(graph.nodes) == 1:
        positions = {next(iter(graph.nodes)): (0.0, 0.0)}
    else:
        positions = nx.spring_layout(graph, seed=42, k=0.7 / np.sqrt(max(len(graph.nodes), 2)))

    score_arr = np.array(scores, dtype=float)
    max_abs = float(np.max(np.abs(score_arr))) if score_arr.size else 0.0
    nx.draw_networkx_edges(graph, positions, ax=ax, width=1.5, edge_color="#7F8C8D", alpha=0.8)

    for fi in graph.nodes:
        x, y = positions[fi]
        score = float(graph.nodes[fi]["score"])
        if max_abs > 1e-12:
            norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
            edge_color = plt.cm.RdBu_r(norm(score))
        else:
            edge_color = "#95A5A6"
        image = render_fragment_image(
            parent_mol,
            frag_atom_indices[fi],
            fallback_smiles=frag_smiles_list[fi] if fi < len(frag_smiles_list) else "",
        )
        if image is not None:
            zoom = 0.26 + 0.08 * abs(score) / max(max_abs, 1e-12)
            ab = AnnotationBbox(
                OffsetImage(image, zoom=zoom),
                (x, y),
                frameon=True,
                bboxprops={
                    "edgecolor": edge_color,
                    "linewidth": 2.5,
                    "boxstyle": "circle,pad=0.55",
                    "facecolor": "white",
                    "alpha": 0.98,
                },
            )
            ax.add_artist(ab)
        text = (
            f"F{fi}\n"
            f"{wrap_label(frag_smiles_list[fi] if fi < len(frag_smiles_list) else '')}\n"
            f"{method.upper()}={score:+.2f}"
        )
        ax.text(
            x,
            y - 0.32,
            text,
            ha="center",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#2C3E50", "alpha": 0.9},
        )
    ax.set_axis_off()
    ax.set_title(f"BRICS {method.upper()}-SME", fontsize=11)


def save_brics_figure(out_path, mol, compound, observed, predicted, brics_rows, method):
    frag_atom_indices, frag_smiles_list, cross_edges = extended_brics_fragmentize(mol)
    score_by_atoms = {
        tuple(sorted(parse_atom_indices(row["AtomIndices"]))): float(row["Attr_Mean"])
        for _, row in brics_rows.iterrows()
    }

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.4])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    mol_img = render_molecule_image(mol, size=(460, 360))
    ax0.imshow(mol_img)
    ax0.axis("off")
    ax0.set_title("Molecule", fontsize=11)

    draw_brics_graph_panel(ax1, mol, frag_atom_indices, frag_smiles_list, cross_edges, score_by_atoms, method)

    residual = float(predicted) - float(observed)
    fig.suptitle(
        f"{compound}\nobs={observed:.2f}  pred={predicted:.2f}  delta={residual:+.2f}",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def pick_top_fg_rows(fg_rows):
    """Return (top_negative, top_positive) rows — only where the sign actually matches."""
    fg_rows = fg_rows.sort_values("Attr_Mean", ascending=True)
    neg_candidates = fg_rows[fg_rows["Attr_Mean"] < 0]
    pos_candidates = fg_rows[fg_rows["Attr_Mean"] > 0]
    neg = neg_candidates.head(1) if len(neg_candidates) else pd.DataFrame()
    pos = pos_candidates.tail(1) if len(pos_candidates) else pd.DataFrame()
    return neg, pos


def save_fg_figure(out_path, mol, compound, observed, predicted, fg_rows, method):
    if fg_rows.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        img = render_molecule_image(mol, size=(520, 360))
        ax.imshow(img)
        ax.axis("off")
        residual = float(predicted) - float(observed)
        ax.set_title(
            f"{compound}\nobs={observed:.2f}  pred={predicted:.2f}  delta={residual:+.2f}\n"
            "No functional-group SMARTS matched",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    neg_rows, pos_rows = pick_top_fg_rows(fg_rows)
    fg_plot = fg_rows.sort_values("Attr_Mean")
    if len(fg_plot) > TOP_FG_BAR:
        fg_plot = pd.concat(
            [fg_plot.head(TOP_FG_BAR // 2), fg_plot.tail(TOP_FG_BAR - TOP_FG_BAR // 2)]
        ).drop_duplicates(subset=["fg_id", "AtomIndices", "Attr_Mean"])

    has_pos = len(pos_rows) > 0
    has_neg = len(neg_rows) > 0

    # Layout: if only one side exists, use a single-row left panel
    if has_pos and has_neg:
        fig = plt.figure(figsize=(15, 9))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.0])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[:, 1])
    else:
        fig = plt.figure(figsize=(15, 6))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = None
        ax2 = fig.add_subplot(gs[0, 1])

    if has_pos:
        row = pos_rows.iloc[0]
        img = render_molecule_image(
            mol,
            highlight_atoms=parse_atom_indices(row["AtomIndices"]),
            legend=f"Top positive: {row['fg_name']} ({row['Attr_Mean']:+.2f})",
            highlight_color=(0.83, 0.33, 0.33),
        )
        ax0.imshow(img)
        ax0.axis("off")
    elif has_neg:
        # No positive: use ax0 for top negative instead
        row = neg_rows.iloc[0]
        img = render_molecule_image(
            mol,
            highlight_atoms=parse_atom_indices(row["AtomIndices"]),
            legend=f"Top negative: {row['fg_name']} ({row['Attr_Mean']:+.2f})",
            highlight_color=(0.30, 0.45, 0.82),
        )
        ax0.imshow(img)
        ax0.axis("off")
    else:
        ax0.axis("off")

    if ax1 is not None:
        if has_neg:
            row = neg_rows.iloc[0]
            img = render_molecule_image(
                mol,
                highlight_atoms=parse_atom_indices(row["AtomIndices"]),
                legend=f"Top negative: {row['fg_name']} ({row['Attr_Mean']:+.2f})",
                highlight_color=(0.30, 0.45, 0.82),
            )
            ax1.imshow(img)
            ax1.axis("off")
        else:
            ax1.axis("off")

    colors = ["#4c72b0" if v < 0 else "#c44e52" for v in fg_plot["Attr_Mean"]]
    labels = [
        f"{name} [{len(parse_atom_indices(atoms))}]"
        for name, atoms in zip(fg_plot["fg_name"], fg_plot["AtomIndices"])
    ]
    ax2.barh(labels, fg_plot["Attr_Mean"], color=colors)
    ax2.axvline(0.0, color="black", lw=1)
    ax2.set_xlabel(f"{method.upper()} SME attribution")
    ax2.set_title(f"Functional-group {method.upper()}-SME", fontsize=11)

    residual = float(predicted) - float(observed)
    fig.suptitle(
        f"{compound}\nobs={observed:.2f}  pred={predicted:.2f}  delta={residual:+.2f}",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def sample_meta_from_tables(fg_df, brics_df):
    frames = []
    if not fg_df.empty:
        frames.append(
            fg_df.groupby(["SampleIdx", "Compound", "SMILES", "Observed", "Pred_Mean"], as_index=False)
            .size()
            .drop(columns=["size"])
        )
    if not brics_df.empty:
        frames.append(
            brics_df.groupby(["SampleIdx", "Compound", "SMILES", "Observed", "Pred_Mean"], as_index=False)
            .size()
            .drop(columns=["size"])
        )
    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["SampleIdx", "Compound", "SMILES", "Observed", "Pred_Mean"])
        .sort_values("SampleIdx")
        .reset_index(drop=True)
    )


def render_method(method, mode, fg_rulebook, render, max_compounds=None):
    fg_df, brics_df = load_tables(method, mode, fg_rulebook, render)
    method_dir = method_sme_dir(method, fg_rulebook)
    out_suffix = f"{method}_{mode}{rulebook_suffix(fg_rulebook)}"
    brics_out_dir = os.path.join(
        method_dir,
        f"sme_brics_individual_all_compounds_{MODEL_TAG}_{out_suffix}",
    )
    fg_out_dir = os.path.join(
        method_dir,
        f"sme_fg_individual_all_compounds_{MODEL_TAG}_{out_suffix}",
    )
    if render in ["brics", "both"]:
        os.makedirs(brics_out_dir, exist_ok=True)
    if render in ["fg", "both"]:
        os.makedirs(fg_out_dir, exist_ok=True)

    sample_meta = sample_meta_from_tables(fg_df, brics_df)
    if max_compounds is not None:
        sample_meta = sample_meta.head(int(max_compounds)).copy()

    print(
        f"\n=== Rendering {method.upper()} {mode} "
        f"(FG rulebook={fg_rulebook}, render={render}): {len(sample_meta)} compounds ==="
    )
    for k, meta in enumerate(sample_meta.to_dict("records"), start=1):
        sample_idx = int(meta["SampleIdx"])
        compound = str(meta["Compound"])
        smiles = str(meta["SMILES"])
        observed = float(meta["Observed"])
        predicted = float(meta["Pred_Mean"])
        mol = build_parent_mol(smiles)
        if mol is None:
            print(f"[SKIP] RDKit parse failed: {compound}")
            continue

        fg_rows = fg_df[fg_df["SampleIdx"] == sample_idx].copy()
        brics_rows = (
            brics_df[brics_df["SampleIdx"] == sample_idx].copy()
            if not brics_df.empty
            else pd.DataFrame()
        )

        brics_path = os.path.join(brics_out_dir, f"{sample_idx:03d}_{safe_name(compound)}.png")
        fg_path = os.path.join(fg_out_dir, f"{sample_idx:03d}_{safe_name(compound)}.png")

        if render in ["brics", "both"]:
            save_brics_figure(brics_path, mol, compound, observed, predicted, brics_rows, method)
        if render in ["fg", "both"]:
            save_fg_figure(fg_path, mol, compound, observed, predicted, fg_rows, method)

        if k % 25 == 0 or k == len(sample_meta):
            print(f"[{k}/{len(sample_meta)}] rendered {compound}")

    if render in ["brics", "both"]:
        print(f"Saved BRICS SME figures -> {brics_out_dir}")
    if render in ["fg", "both"]:
        print(f"Saved FG SME figures    -> {fg_out_dir}")


def main():
    args = parse_args()
    methods = ["shap", "ig"] if args.method == "both" else [args.method]
    if args.method == "true" and args.mode == "oof":
        args.mode = "full"  # true-SME output always uses "full" in the filename
    for method in methods:
        render_method(method, args.mode, args.fg_rulebook, args.render, args.max_compounds)


if __name__ == "__main__":
    main()
