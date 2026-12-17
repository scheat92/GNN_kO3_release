"""Conditional, held-out alkene masking. Both variants keep global descriptors fixed."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from rdkit import Chem

ALKENE = Chem.MolFromSmarts("[CX3]=[CX3]")


def atom_pairs(sdf_path, graph, row_id):
    """Use the SDF order of the fitted graph. Select matched-size controls before inference."""
    mol = Chem.MolFromMolBlock(Path(sdf_path).read_bytes().decode("latin-1"), removeHs=True, sanitize=True)
    if mol is None or mol.GetNumAtoms() != graph.x.shape[0]:
        raise ValueError(f"SDF atom mismatch at row {row_id}")
    bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    edges = {tuple(sorted(e)) for e in graph.edge_index.cpu().T.tolist() if e[0] != e[1]}
    if edges != bonds:
        raise ValueError(f"SDF adjacency mismatch at row {row_id}")
    if mol.GetNumAtoms() <= 2:
        return []
    targets = sorted(set(tuple(sorted(match)) for match in mol.GetSubstructMatches(ALKENE)))
    tagged = {atom for pair in targets for atom in pair}
    candidates = sorted(pair for pair in bonds if not tagged.intersection(pair))
    rng = np.random.default_rng(1207 + int(row_id))
    if candidates and targets:
        choice = rng.choice(len(candidates), min(len(candidates), len(targets)), replace=False)
        controls = [candidates[i] for i in choice]
    else:
        controls = []
    return [("alkene", p) for p in targets] + [("control", p) for p in controls]


@torch.inference_mode()
def masked(model, graph, pair, mode):
    """Reproduce the two-layer GINE forward, omitting masked nodes from both pools."""
    keep = torch.ones(graph.x.shape[0], device=graph.x.device, dtype=torch.bool)
    keep[list(pair)] = False
    if not keep.any():
        raise ValueError("A mask cannot cover the entire graph")
    src, dst = graph.edge_index
    if mode == "all_incident":
        edges = keep[src] & keep[dst]
    elif mode == "internal_only":
        edges = keep[src] | keep[dst]
    else:
        raise ValueError(mode)
    idx, attr = graph.edge_index[:, edges], graph.edge_attr[edges]
    h = F.relu(model.conv1(model.node_encoder(graph.x), idx, attr))
    h = F.relu(model.conv2(model.bridge(model.dropout(h)), idx, attr))[keep]
    h = torch.cat((h.mean(dim=0, keepdim=True), h.max(dim=0, keepdim=True).values, graph.tabular.reshape(1, -1)), dim=1)
    h = model.dropout(F.relu(model.fc1(h)))
    return model.fc_out(F.relu(model.fc2(h))).item()

