"""
utils/mol_features.py
=====================
OpenBabel-based molecular feature extraction for the GNN-kO3 pipeline.
All functions that touch OBMol / pybel objects live here.

What lives here
---------------
  Constants   : ATOMIC_FEATURE_NAMES, TABULAR_FEATURE_NAMES, NORM_INDICES
                TABULAR_FEATURE_NAMES_V23  (9-feature set for v4_23+)
  Singletons  : GASTEIGER_MODEL (OBChargeModel), atomic_df (element property table)
  Functions   : lone_pair_count
                get_ring_size, get_ez_flag        (bond-level helpers)
                read_sdf_graph                    (SDF → atom list + edge list + OBMol)
                get_atom_features_raw             (OBMol → (n_atoms, 16) float64 array)
                compute_tabular_features          (SMILES → 5-element list)
                compute_tabular_features_v23      (SMILES → 9-element list, v4_23+)

Node feature layout (NODE_DIM = 16, index → name)
--------------------------------------------------
  0  Group               6  Electron Affinity    12 Formal Charge
  1  Period              7  Density              13 Is Aromatic
  2  Electronegativity   8  Atomic Mass          14 Lone Pair Count
  3  Covalent Radius     9  Atomic Volume        15 Fukui f-
  4  Valence e-         10  Gasteiger Charge
  5  Ionization Energy  11  Hybridization
  ↑ indices 0-9: from atomic_df (MinMax-scaled project-wide)
  ↑ indices 10-15: computed per molecule; NORM_INDICES = [10,11,12,14,15]
    are fold-locally normalised; index 13 (Is Aromatic) is already 0/1.

Tabular feature layout (TAB_DIM = 5, index → name)  [v4_20 and earlier]
---------------------------------------------------
  0 TPSA   1 n_aliphatic_CC   2 n_aromatic_rings   3 n_nitrogen   4 HOMO_eV

Tabular feature layout v23 (TAB_DIM = 9, index → name)  [v4_23+]
------------------------------------------------------------------
  0 TPSA              1 n_aliphatic_CC      2 n_aromatic_rings
  3 n_nitrogen        4 HOMO_eV
  5 net_hammett_sigma   — Σσ(EDG) − Σσ(EWG) for all aromatic substituents
  6 global_max_fukui    — max Fukui f⁻ over all heavy atoms
  7 reactive_site_sigma_op — Σσ at ortho+para of most reactive aromatic site
  8 most_neg_charge     — min Gasteiger charge among heavy atoms

Gasteiger charges
-----------------
  Computed via OpenBabel (OBChargeModel "gasteiger") inside get_atom_features_raw.
  Cannot be pre-computed independently because the OBMol object is required.
  HOMO and Fukui f- ARE pre-computed (QM calculations) and loaded from pkl files
  in the main training script — they are passed in as arguments.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from openbabel import openbabel, pybel

# Resolve ROOT so project_paths is importable regardless of CWD
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR  = os.path.dirname(_UTILS_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from project_paths import ATOMIC_FEATURES_XLSX

openbabel.obErrorLog.SetOutputLevel(0)
warnings.filterwarnings("ignore")

# ── Feature name lists (used for Excel headers and norm-param JSON) ────────────

ATOMIC_FEATURE_NAMES = [
    "Group", "Period", "Electronegativity", "Covalent Radius", "Valence e-",
    "Ionization Energy", "Electron Affinity", "Density", "Atomic Mass",
    "Atomic Volume", "Gasteiger Charge", "Hybridization", "Formal Charge",
    "Is Aromatic", "Lone Pair Count", "Fukui f-",
]  # length 16 = NODE_DIM

TABULAR_FEATURE_NAMES = ["TPSA", "n_aliphatic_CC", "n_aromatic_rings", "n_nitrogen", "HOMO_eV"]

# Indices in ATOMIC_FEATURE_NAMES that require fold-local min-max normalisation.
# Excluded: 0-9 (already project-globally scaled via atomic_df),
#           13 (Is Aromatic, already binary 0/1).
NORM_INDICES = [10, 11, 12, 14, 15]

# ── Element property table (project-globally min-max scaled at load time) ──────

atomic_df = pd.read_excel(str(ATOMIC_FEATURES_XLSX), index_col=0)
atomic_df = atomic_df[[
    "Group number", "Period number", "Electronegativity (Pauling scale)",
    "Covalent radii (pm)", "Valence electrons", "Ionization energy (eV)",
    "Electron affinity (eV)", "Density (g/cm^3)", "Atomic mass (g/mol)",
    "Atomic volume (cm^3/mol)",
]]
atomic_df = (atomic_df - atomic_df.min()) / (atomic_df.max() - atomic_df.min())

# ── Gasteiger charge model singleton ──────────────────────────────────────────
# Instantiated once at import; reused across all molecules.

GASTEIGER_MODEL = openbabel.OBChargeModel.FindType("gasteiger")
if GASTEIGER_MODEL is None:
    raise RuntimeError("OpenBabel Gasteiger charge model not found.")

# ── Lone pair count ───────────────────────────────────────────────────────────

VALENCE_ELECTRONS = {
    1: 1, 2: 2, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7, 18: 8, 19: 1, 20: 2,
    33: 5, 34: 6, 35: 7, 36: 8, 51: 5, 52: 6, 53: 7, 54: 8,
}


def lone_pair_count(atomic_num: int, formal_charge: int, n_bonds: int) -> float:
    val_e = VALENCE_ELECTRONS.get(atomic_num, 0)
    return max(0.0, (val_e - abs(formal_charge) - n_bonds) / 2.0)


# ── Bond-level helpers ────────────────────────────────────────────────────────

def get_ring_size(bond, mol) -> int:
    """Smallest SSSR ring containing this bond; 0 if not in a ring."""
    if not bond.IsInRing():
        return 0
    begin_idx = bond.GetBeginAtomIdx()
    end_idx   = bond.GetEndAtomIdx()
    min_size  = 999
    for ring in mol.GetSSSR():
        ring_atoms = list(ring._path)
        if begin_idx in ring_atoms and end_idx in ring_atoms:
            min_size = min(min_size, len(ring_atoms))
    return min_size if min_size < 999 else 0


def get_ez_flag(bond, mol) -> float:
    """
    E/Z stereo flag for C=C bonds: +1.0 (cis), -1.0 (trans), 0.0 (none/N/A).
    Returns 0.0 for aromatic bonds, non-CC double bonds, or when stereo is unknown.
    """
    if bond.IsAromatic() or bond.GetBondOrder() != 2:
        return 0.0
    if (mol.GetAtom(bond.GetBeginAtomIdx()).GetAtomicNum() != 6 or
            mol.GetAtom(bond.GetEndAtomIdx()).GetAtomicNum() != 6):
        return 0.0
    try:
        facade  = openbabel.OBStereoFacade(mol)
        bond_id = bond.GetId()
        if facade.HasCisTransStereo(bond_id):
            ct = facade.GetCisTransStereo(bond_id)
            begin_nbrs = [
                a.GetId() for a in openbabel.OBAtomAtomIter(mol.GetAtom(bond.GetBeginAtomIdx()))
                if a.GetIdx() != bond.GetEndAtomIdx()
            ]
            end_nbrs = [
                a.GetId() for a in openbabel.OBAtomAtomIter(mol.GetAtom(bond.GetEndAtomIdx()))
                if a.GetIdx() != bond.GetBeginAtomIdx()
            ]
            if begin_nbrs and end_nbrs:
                return 1.0 if ct.IsCis(begin_nbrs[0], end_nbrs[0]) else -1.0
    except Exception:
        pass
    return 0.0


# ── Graph builder ─────────────────────────────────────────────────────────────

def read_sdf_graph(filepath: str):
    """
    Parse an SDF file into graph components.

    Returns
    -------
    atom_nums : list[int]          atomic numbers (heavy atoms only; H implicit)
    ei_list   : list[(int, int)]   undirected edge list, each edge stored twice
    ef_list   : list[list[float]]  edge features [bond_order_norm, is_conjugated,
                                    is_in_ring, ring_size_norm, ez_flag]
    mol       : OBMol              for downstream Gasteiger charge computation
    """
    conv = openbabel.OBConversion()
    conv.SetInFormat("sdf")
    mol = openbabel.OBMol()
    conv.ReadFile(mol, filepath)
    mol.SetDimension(2)
    openbabel.StereoFrom2D(mol)

    atom_nums = [a.GetAtomicNum() for a in openbabel.OBMolAtomIter(mol)]
    hyb       = {a.GetIdx(): a.GetHyb() for a in openbabel.OBMolAtomIter(mol)}

    ei_list, ef_list = [], []
    for bond in openbabel.OBMolBondIter(mol):
        i = bond.GetBeginAtomIdx() - 1
        j = bond.GetEndAtomIdx()   - 1
        order            = 1.5 if bond.IsAromatic() else bond.GetBondOrder()
        bond_order_norm  = (order - 1) / 2.0
        is_conjugated    = float(hyb.get(i + 1, 3) <= 2 and hyb.get(j + 1, 3) <= 2)
        is_in_ring       = float(bond.IsInRing())
        ring_size_norm   = get_ring_size(bond, mol) / 10.0
        ez_flag          = get_ez_flag(bond, mol)
        feat = [bond_order_norm, is_conjugated, is_in_ring, ring_size_norm, ez_flag]
        ei_list.extend([(i, j), (j, i)])
        ef_list.extend([feat, feat])

    return atom_nums, ei_list, ef_list, mol


# ── Atom feature matrix builder ───────────────────────────────────────────────

def get_atom_features_raw(atom_numbers: list, mol, fukui_arr) -> np.ndarray:
    """
    Build the (n_atoms, 16) raw atom feature matrix for one molecule.
    Gasteiger charges are computed here via GASTEIGER_MODEL singleton.
    fukui_arr: pre-computed Fukui f- values (from pkl), length >= n_atoms.
    Returns float64 array; fold-local normalisation applied later in main script.
    """
    GASTEIGER_MODEL.ComputeCharges(mol)
    rows = []
    for idx, n in enumerate(atom_numbers):
        sym  = pybel.ob.GetSymbol(n)
        atom = mol.GetAtom(idx + 1)
        elem = atomic_df.loc[sym].values.tolist() if sym in atomic_df.index else [0.0] * 10
        fc      = atom.GetFormalCharge()
        n_bonds = atom.GetExplicitValence()
        lp      = lone_pair_count(n, fc, n_bonds)
        fk      = float(fukui_arr[idx]) if idx < len(fukui_arr) else 0.0
        rows.append(elem + [
            atom.GetPartialCharge(),  # 10 Gasteiger
            float(atom.GetHyb()),     # 11 Hybridization
            float(fc),                # 12 Formal Charge
            float(atom.IsAromatic()), # 13 Is Aromatic
            lp,                       # 14 Lone Pair Count
            fk,                       # 15 Fukui f-
        ])
    return np.array(rows, dtype=np.float64)


# ── Tabular feature builder ───────────────────────────────────────────────────

def compute_tabular_features(smiles: str, homo_ev: float) -> list:
    """
    Compute 5 molecule-level tabular features from SMILES + pre-computed HOMO.
    Returns [TPSA, n_aliphatic_CC, n_aromatic_rings, n_nitrogen, homo_ev].
    n_aliphatic_CC: non-aromatic C=C bonds (ozone electrophilic addition targets).
    """
    pmol  = pybel.readstring("smi", smiles)
    descs = pmol.calcdesc(["TPSA"])

    conv = openbabel.OBConversion()
    conv.SetInFormat("smi")
    mol = openbabel.OBMol()
    conv.ReadString(mol, smiles)

    rings      = list(mol.GetSSSR())
    n_aromatic = sum(1 for r in rings if r.IsAromatic())
    n_aliphatic_cc = sum(
        1 for bond in openbabel.OBMolBondIter(mol)
        if not bond.IsAromatic()
        and bond.GetBondOrder() == 2
        and mol.GetAtom(bond.GetBeginAtomIdx()).GetAtomicNum() == 6
        and mol.GetAtom(bond.GetEndAtomIdx()).GetAtomicNum() == 6
    )
    n_nitrogen = sum(1 for a in openbabel.OBMolAtomIter(mol) if a.GetAtomicNum() == 7)

    return [descs["TPSA"], n_aliphatic_cc, n_aromatic, n_nitrogen, homo_ev]


# ══════════════════════════════════════════════════════════════════════════════
# v4_23 tabular features — 4 additional molecule-level descriptors
# ══════════════════════════════════════════════════════════════════════════════

TABULAR_FEATURE_NAMES_V23 = [
    "TPSA", "n_aliphatic_CC", "n_aromatic_rings", "n_nitrogen", "HOMO_eV",
    "net_hammett_sigma", "global_max_fukui", "reactive_site_sigma_op", "most_neg_charge",
]

# Lazy-initialised RDKit Chem (imported here to keep OBabel-only baseline intact)
_rdkit_chem = None
_rdkit_allchem = None

def _rdkit():
    global _rdkit_chem, _rdkit_allchem
    if _rdkit_chem is None:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        _rdkit_chem = Chem
        _rdkit_allchem = AllChem
    return _rdkit_chem, _rdkit_allchem


def _sigma_at_ring_atom(mol, ring_atom_idx: int, ring_set: set) -> float:
    """
    Return sum of Hammett σ_para values for substituents attached to ring_atom_idx
    that are outside the aromatic ring system.

    Atom-type based classification avoids SMARTS ordering ambiguity.
    σ_para reference values: Hansch et al. 1991, March's Advanced Organic Chemistry.
    """
    atom = mol.GetAtomWithIdx(ring_atom_idx)
    total = 0.0
    for nbr in atom.GetNeighbors():
        nbr_idx = nbr.GetIdx()
        if nbr_idx in ring_set:
            continue
        num    = nbr.GetAtomicNum()
        charge = nbr.GetFormalCharge()
        n_hs   = nbr.GetTotalNumHs()

        if num == 8:
            if charge == -1:           total += -1.00   # O⁻  phenoxide (strong EDG)
            elif n_hs > 0:             total += -0.37   # OH  phenol
            else:                      total += -0.27   # OR  aryl ether
        elif num == 7:
            if charge == 1:            total += +0.78   # N⁺  (e.g. N-oxide, ammonium)
            elif n_hs == 2:            total += -0.66   # NH2 primary amine
            elif n_hs == 1:            total += -0.61   # NHR secondary amine
            else:                      total += -0.83   # NR2 tertiary amine
        elif num == 6:
            Chem, _ = _rdkit()
            nbr_nbrs = list(nbr.GetNeighbors())
            # Detect CN (nitrile): C triple-bonded to N
            has_triple_n = any(
                mol.GetBondBetweenAtoms(nbr_idx, n.GetIdx()).GetBondTypeAsDouble() == 3.0
                and n.GetAtomicNum() == 7
                for n in nbr_nbrs
            )
            # Detect C=O (carbonyl family)
            carbonyl_o = [
                n for n in nbr_nbrs
                if n.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(nbr_idx, n.GetIdx()).GetBondTypeAsDouble() == 2.0
            ]
            # Detect CF3: three F attached to this C
            n_fluoro = sum(1 for n in nbr_nbrs if n.GetAtomicNum() == 9)
            # Detect nitro via N: handled in num==7 above; skip here
            if has_triple_n:
                total += +0.66   # CN
            elif n_fluoro >= 3:
                total += +0.54   # CF3
            elif carbonyl_o:
                o_count  = sum(1 for n in nbr_nbrs if n.GetAtomicNum() == 8)
                n_count  = sum(1 for n in nbr_nbrs if n.GetAtomicNum() == 7)
                has_ch   = nbr.GetTotalNumHs() > 0
                if n_count:           total += +0.36   # CONH
                elif o_count >= 2:    total += +0.45   # COOH / COOR
                elif has_ch:          total += +0.44   # CHO aldehyde
                else:                 total += +0.50   # COR ketone
            else:
                total += -0.17   # alkyl
        elif num == 16:
            # Sulfur: count oxygen neighbours for SO2 / SO3H
            n_ox = sum(1 for n in nbr.GetNeighbors() if n.GetAtomicNum() == 8)
            if n_ox >= 3:   total += +0.50   # SO3H
            elif n_ox >= 2: total += +0.64   # SO2R
            else:           total += -0.15   # SR thioether
        elif num == 9:   total += +0.06   # ArF
        elif num == 17:  total += +0.23   # ArCl
        elif num == 35:  total += +0.23   # ArBr
        elif num == 53:  total += +0.18   # ArI
        # H implicit (not listed), unknown atoms: contribute 0

    return total


def _reactive_priority(mol, ring_atom_idx: int, ring_set: set) -> int:
    """
    Priority score for O3 reactivity of the substituent at ring_atom_idx.
    phenoxide(10) > phenol(8) > ArNH2(7) > ArNHR(6) > ArNR2(5) > none(0)
    """
    atom = mol.GetAtomWithIdx(ring_atom_idx)
    best = 0
    for nbr in atom.GetNeighbors():
        if nbr.GetIdx() in ring_set:
            continue
        num    = nbr.GetAtomicNum()
        charge = nbr.GetFormalCharge()
        n_hs   = nbr.GetTotalNumHs()
        if num == 8 and charge == -1:  best = max(best, 10)
        elif num == 8 and n_hs > 0:    best = max(best, 8)
        elif num == 7 and n_hs == 2:   best = max(best, 7)
        elif num == 7 and n_hs == 1:   best = max(best, 6)
        elif num == 7 and n_hs == 0 and charge != 1:
            best = max(best, 5)
    return best


def _six_membered_aromatic_rings(mol):
    """Return list of (frozenset, tuple) for all 6-membered aromatic rings."""
    rings = []
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) == 6 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            rings.append((frozenset(ring), ring))
    return rings


def _compute_net_hammett_sigma(mol) -> float:
    """
    Sum of Hammett σ for all substituents on any aromatic ring.
    Each unique non-ring neighbour is counted once.
    """
    ar_rings = _six_membered_aromatic_rings(mol)
    if not ar_rings:
        return 0.0
    all_ring_atoms = set(a for rs, _ in ar_rings for a in rs)
    total = 0.0
    counted = set()
    for ring_atom_idx in all_ring_atoms:
        atom = mol.GetAtomWithIdx(ring_atom_idx)
        for nbr in atom.GetNeighbors():
            if nbr.GetIdx() not in all_ring_atoms and nbr.GetIdx() not in counted:
                total += _sigma_at_ring_atom(mol, ring_atom_idx, all_ring_atoms)
                counted.add(nbr.GetIdx())
                break  # one substituent per ring atom; avoid double-adding via multiple nbrs
    return total


def _compute_reactive_site_sigma_op(mol) -> float:
    """
    Sum of Hammett σ at ortho + para positions relative to the most reactive
    aromatic substituent (phenoxide > phenol > ArNH2 > ArNHR > ArNR2).
    Returns 0.0 if no qualifying reactive site found.
    """
    ar_rings = _six_membered_aromatic_rings(mol)
    if not ar_rings:
        return 0.0

    best_priority = 0
    best_ring_set = None
    best_ring_seq = None
    best_pos      = None

    for ring_set, ring_seq in ar_rings:
        for ring_atom_idx in ring_seq:
            p = _reactive_priority(mol, ring_atom_idx, ring_set)
            if p > best_priority:
                best_priority = p
                best_ring_set = ring_set
                best_ring_seq = ring_seq
                best_pos      = ring_atom_idx

    if best_pos is None:
        return 0.0

    ring = list(best_ring_seq)
    i    = ring.index(best_pos)
    ortho_para = [ring[(i + 1) % 6], ring[(i - 1) % 6], ring[(i + 3) % 6]]

    return sum(_sigma_at_ring_atom(mol, pos, best_ring_set) for pos in ortho_para)


def _compute_most_neg_charge(smiles: str) -> float:
    """Minimum Gasteiger partial charge among heavy atoms (OpenBabel)."""
    conv = openbabel.OBConversion()
    conv.SetInFormat("smi")
    mol  = openbabel.OBMol()
    conv.ReadString(mol, smiles)
    GASTEIGER_MODEL.ComputeCharges(mol)
    charges = [a.GetPartialCharge()
               for a in openbabel.OBMolAtomIter(mol) if a.GetAtomicNum() != 1]
    return float(min(charges)) if charges else 0.0


def compute_tabular_features_v23(smiles: str, homo_ev: float, fukui_arr) -> list:
    """
    Compute 9 molecule-level tabular features for v4_23+.

    Parameters
    ----------
    smiles    : canonical SMILES string
    homo_ev   : pre-computed HOMO energy (eV)
    fukui_arr : pre-computed Fukui f⁻ array (length = n_heavy_atoms)

    Returns
    -------
    list of 9 floats in TABULAR_FEATURE_NAMES_V23 order
    """
    base = compute_tabular_features(smiles, homo_ev)   # first 5 unchanged

    Chem, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        max_fukui = float(np.max(fukui_arr)) if len(fukui_arr) > 0 else 0.0
        return base + [0.0, max_fukui, 0.0, 0.0]

    net_sigma    = _compute_net_hammett_sigma(mol)
    max_fukui    = float(np.max(fukui_arr)) if len(fukui_arr) > 0 else 0.0
    site_sigma   = _compute_reactive_site_sigma_op(mol)
    most_neg_q   = _compute_most_neg_charge(smiles)

    return base + [net_sigma, max_fukui, site_sigma, most_neg_q]
