"""
mol_features_GINE_ImplicitH_Kekule_Multi_v4.py
================================================
OpenBabel-based molecular feature extraction for the GNN-kO3 pipeline.
Variant: GINE / ImplicitH / Kekule / Multi-modal v4.

Combined changes
----------------
  - Kekule aromatic bond encoding: explicit integer bond orders (no 1.5 override).
  - v4_29 OMP sigma node features: ortho/meta/para Hammett sigma.
  - v4_30 corrected Hammett sigma_para values for tabular sigma features and
    the ortho/para node sigma columns.

What lives here
---------------
  Constants   : ATOMIC_FEATURE_NAMES, TABULAR_FEATURE_NAMES, NORM_INDICES
                TABULAR_FEATURE_NAMES_V23  (9-feature set for v4_23+)
  Singletons  : GASTEIGER_MODEL (OBChargeModel), atomic_df (element property table)
  Functions   : lone_pair_count
                get_ring_size, get_ez_flag        (bond-level helpers)
                read_sdf_graph                    (SDF -> atom list + edge list + OBMol;
                                                  Kekule aromatic bond encoding,
                                                  drops "Is In Ring" edge feature)
                compute_atom_omp_sigma            (SDF -> (n_atoms, 3) ortho/meta/para sigma;
                                                  RDKit-on-SDF for index parity)
                get_atom_features_raw             (OBMol + SDF -> (n_atoms, 19) float64 array;
                                                  last 3 cols are o/m/p sigma)
                compute_tabular_features          (SMILES -> 5-element list)
                compute_tabular_features_v23      (SMILES -> 9-element list, v4_23+)

Node feature layout (NODE_DIM = 19, index -> name)
--------------------------------------------------
  0  Group               6  Electron Affinity    12 Formal Charge
  1  Period              7  Density              13 Is Aromatic
  2  Electronegativity   8  Atomic Mass          14 Lone Pair Count
  3  Covalent Radius     9  Atomic Volume        15 Fukui f-
  4  Valence e-         10  Gasteiger Charge     16 ortho_sigma   [v4_29+]
  5  Ionization Energy  11  Hybridization        17 meta_sigma    [v4_29+]
                                                 18 para_sigma    [v4_29+]
   indices 0-9: from atomic_df (MinMax-scaled project-wide)
   indices 10-15: computed per molecule; index 13 (Is Aromatic) is already 0/1.
   indices 16-18 [v4_29+]: sum Hammett sigma of substituents at the ortho / meta /
    para ring positions relative to each aromatic ring atom (0.0 for non-
    aromatic-ring atoms). Summed over every 6-membered aromatic ring the atom
    belongs to (fused rings contribute additively).
  NORM_INDICES = [10,11,12,14,15,16,17,18] are fold-locally normalised.

Tabular feature layout (TAB_DIM = 5, index -> name)  [v4_20 and earlier]
---------------------------------------------------
  0 TPSA   1 n_aliphatic_CC   2 n_aromatic_rings   3 n_nitrogen   4 HOMO_eV

Tabular feature layout v23 (TAB_DIM = 9, index -> name)  [v4_23+]
------------------------------------------------------------------
  0 TPSA              1 n_aliphatic_CC      2 n_aromatic_rings
  3 n_nitrogen        4 HOMO_eV
  5 net_hammett_sigma   - sumsigma(EDG) - sumsigma(EWG) for all aromatic substituents
  6 global_max_fukui    - max Fukui f- over all heavy atoms
  7 reactive_site_sigma_op - sumsigma at ortho+para of most reactive aromatic site
  8 most_neg_charge     - min Gasteiger charge among heavy atoms

Gasteiger charges
-----------------
  Computed via OpenBabel (OBChargeModel "gasteiger") inside get_atom_features_raw.
  Cannot be pre-computed independently because the OBMol object is required.
  HOMO and Fukui f- ARE pre-computed (QM calculations) and loaded from pkl files
  in the main training script - they are passed in as arguments.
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
import sys
import warnings

import numpy as np
import pandas as pd
from openbabel import openbabel, pybel

# Resolve ROOT so project_paths is importable regardless of CWD
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR  = str(REPO_ROOT)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from project_paths import ATOMIC_FEATURES_XLSX

openbabel.obErrorLog.SetOutputLevel(0)
warnings.filterwarnings("ignore")

# - Feature name lists (used for Excel headers and norm-param JSON) -

ATOMIC_FEATURE_NAMES = [
    "Group", "Period", "Electronegativity", "Covalent Radius", "Valence e-",
    "Ionization Energy", "Electron Affinity", "Density", "Atomic Mass",
    "Atomic Volume", "Gasteiger Charge", "Hybridization", "Formal Charge",
    "Is Aromatic", "Lone Pair Count", "Fukui f-",
    "ortho_sigma", "meta_sigma", "para_sigma",   # [v4_29+] site-specific Hammett sigma
]  # length 19 = NODE_DIM

TABULAR_FEATURE_NAMES = ["TPSA", "n_aliphatic_CC", "n_aromatic_rings", "n_nitrogen", "HOMO_eV"]

# Indices in ATOMIC_FEATURE_NAMES that require fold-local min-max normalisation.
# Excluded: 0-9 (already project-globally scaled via atomic_df),
#           13 (Is Aromatic, already binary 0/1).
# [v4_29+] 16,17,18 (ortho/meta/para sigma) are fold-locally normalised like 10-15.
NORM_INDICES = [10, 11, 12, 14, 15, 16, 17, 18]

# - Element property table (project-globally min-max scaled at load time) -

atomic_df = pd.read_excel(str(ATOMIC_FEATURES_XLSX), index_col=0)
atomic_df = atomic_df[[
    "Group number", "Period number", "Electronegativity (Pauling scale)",
    "Covalent radii (pm)", "Valence electrons", "Ionization energy (eV)",
    "Electron affinity (eV)", "Density (g/cm^3)", "Atomic mass (g/mol)",
    "Atomic volume (cm^3/mol)",
]]
atomic_df = (atomic_df - atomic_df.min()) / (atomic_df.max() - atomic_df.min())

# - Gasteiger charge model singleton -
# Instantiated once at import; reused across all molecules.

GASTEIGER_MODEL = openbabel.OBChargeModel.FindType("gasteiger")
if GASTEIGER_MODEL is None:
    raise RuntimeError("OpenBabel Gasteiger charge model not found.")

# - Lone pair count -

VALENCE_ELECTRONS = {
    1: 1, 2: 2, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7, 18: 8, 19: 1, 20: 2,
    33: 5, 34: 6, 35: 7, 36: 8, 51: 5, 52: 6, 53: 7, 54: 8,
}


def lone_pair_count(atomic_num: int, formal_charge: int, total_valence: int,
                    radical_electrons: int = 0) -> float:
    """Formal electron-pair count for a valence-defined molecular graph."""
    if atomic_num not in VALENCE_ELECTRONS:
        raise ValueError(f"Unsupported element for lone-pair counting: {atomic_num}")
    electrons = VALENCE_ELECTRONS[atomic_num] - formal_charge - total_valence - radical_electrons
    if electrons < 0 or electrons % 2:
        raise ValueError("Inconsistent valence, radical count or charge for lone-pair counting")
    return electrons / 2.0


# - Bond-level helpers -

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


# - Graph builder -

def read_sdf_graph(filepath: str):
    """
    Parse an SDF file into graph components.

    Returns
    -------
    atom_nums : list[int]          atomic numbers (heavy atoms only; H implicit)
    ei_list   : list[(int, int)]   undirected edge list, each edge stored twice
    ef_list   : list[list[float]]  edge features [bond_order_norm, is_conjugated,
                                    ring_size_norm, ez_flag]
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
        # Kekule aromatic encoding: explicit integer bond orders (no 1.5 override).
        # is_in_ring edge feature still dropped.
        order            = bond.GetBondOrder()
        bond_order_norm  = (order - 1) / 2.0
        is_conjugated    = float(hyb.get(i + 1, 3) <= 2 and hyb.get(j + 1, 3) <= 2)
        ring_size_norm   = get_ring_size(bond, mol) / 10.0
        ez_flag          = get_ez_flag(bond, mol)
        feat = [bond_order_norm, is_conjugated, ring_size_norm, ez_flag]
        ei_list.extend([(i, j), (j, i)])
        ef_list.extend([feat, feat])

    return atom_nums, ei_list, ef_list, mol


# - Site-specific per-atom Hammett sigma  [v4_29+] -

def compute_atom_omp_sigma(sdf_path: str, n_atoms: int) -> np.ndarray:
    """
    [v4_29+] Per-atom site-specific Hammett sigma node features.

    For every atom that belongs to one or more 6-membered aromatic rings,
    returns the summed Hammett sigma of substituents located at the ortho / meta /
    para ring positions *relative to that atom*. Atoms not in a 6-membered
    aromatic ring get [0, 0, 0]. When an atom is shared by several aromatic
    rings (fused systems such as naphthalene) the contributions of all those
    rings are added (per the v4_29 design decision).

    The molecule is read from the SDF with RDKit so atom indices stay aligned
    with the OpenBabel ordering used by read_sdf_graph and the node feature
    matrix - both parsers preserve the SDF atom-block order.

    Note: the ortho/para columns use sigma_para values, the meta column uses
    sigma_meta values (sigma_meta != sigma_para - e.g. OCH3 is +0.12 meta vs -0.27 para).
    sigma_ortho has no reliable standard table, so ortho is approximated by sigma_para.
    Classification reuses _classify_substituent, shared with the v4_23 tabular
    sigma features. A known limitation: at a ring-fusion atom the bond into the
    adjacent fused ring is scored as an alkyl substituent.

    Parameters
    ----------
    sdf_path : path to the SDF file (the same file read by read_sdf_graph)
    n_atoms  : heavy-atom count expected by the caller (OBMol atom count)

    Returns
    -------
    np.ndarray of shape (n_atoms, 3), columns = [ortho_sigma, meta_sigma, para_sigma].
    All zeros if sdf_path is None, the SDF cannot be parsed, or the atom
    counts disagree (RDKit vs OBMol) - keeps row count aligned with the caller.
    """
    omp = np.zeros((n_atoms, 3), dtype=np.float64)
    if not sdf_path:
        return omp

    Chem, _ = _rdkit()
    mol = Chem.MolFromMolFile(sdf_path, removeHs=True)
    if mol is None or mol.GetNumAtoms() != n_atoms:
        return omp

    for ring_set, ring_seq in _six_membered_aromatic_rings(mol):
        ring = list(ring_seq)
        for i, atom_idx in enumerate(ring):
            omp[atom_idx, 0] += (_sigma_at_ring_atom(mol, ring[(i + 1) % 6], ring_set)
                                 + _sigma_at_ring_atom(mol, ring[(i - 1) % 6], ring_set))
            omp[atom_idx, 1] += (_sigma_at_ring_atom(mol, ring[(i + 2) % 6], ring_set, "meta")
                                 + _sigma_at_ring_atom(mol, ring[(i - 2) % 6], ring_set, "meta"))
            omp[atom_idx, 2] +=  _sigma_at_ring_atom(mol, ring[(i + 3) % 6], ring_set)
    return omp


# - Atom feature matrix builder -

def get_atom_features_raw(atom_numbers: list, mol, fukui_arr, sdf_path=None) -> np.ndarray:
    """
    Build the (n_atoms, 19) raw atom feature matrix for one molecule.
    Gasteiger charges are computed here via GASTEIGER_MODEL singleton.
    fukui_arr: pre-computed Fukui f- values (from pkl), length >= n_atoms.

    [v4_29+] sdf_path: path to the molecule's SDF. When supplied, columns
    16-18 hold the ortho/meta/para site-specific Hammett sigma (see
    compute_atom_omp_sigma). When None, those columns are all zero.

    Returns float64 array; fold-local normalisation applied later in main script.
    """
    from pathlib import Path
    Chem, _ = _rdkit()
    conversion = pybel.ob.OBConversion()
    conversion.SetOutFormat("mol")
    block = (Path(sdf_path).read_bytes().decode("latin1") if sdf_path
             else conversion.WriteString(mol))
    electronic_mol = Chem.MolFromMolBlock(block, removeHs=True)
    if electronic_mol is None or [a.GetAtomicNum() for a in electronic_mol.GetAtoms()] != list(atom_numbers):
        raise ValueError("Cannot align the electron-count structure to the heavy-atom graph.")
    GASTEIGER_MODEL.ComputeCharges(mol)
    rows = []
    for idx, n in enumerate(atom_numbers):
        sym  = pybel.ob.GetSymbol(n)
        atom = mol.GetAtom(idx + 1)
        elem = atomic_df.loc[sym].values.tolist() if sym in atomic_df.index else [0.0] * 10
        fc      = atom.GetFormalCharge()
        rd_atom = electronic_mol.GetAtomWithIdx(idx)
        if rd_atom.GetFormalCharge() != fc:
            raise ValueError("The two graph readers disagree on formal charge.")
        lp = lone_pair_count(n, fc, atom.GetTotalValence(), rd_atom.GetNumRadicalElectrons())
        fk      = float(fukui_arr[idx]) if idx < len(fukui_arr) else 0.0
        rows.append(elem + [
            atom.GetPartialCharge(),  # 10 Gasteiger
            float(atom.GetHyb()),     # 11 Hybridization
            float(fc),                # 12 Formal Charge
            float(atom.IsAromatic()), # 13 Is Aromatic
            lp,                       # 14 Lone Pair Count
            fk,                       # 15 Fukui f-
        ])
    base = np.array(rows, dtype=np.float64)                      # (n_atoms, 16)
    omp  = compute_atom_omp_sigma(sdf_path, base.shape[0])        # (n_atoms, 3)  [v4_29+]
    return np.hstack([base, omp])                                # (n_atoms, 19)


# - Tabular feature builder -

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


# -
# v4_23 tabular features - 4 additional molecule-level descriptors
# -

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


# Hammett sigma reference tables, keyed by substituent class.
# sigma_para values are corrected to v4_30 literature-standard values.
# sigma_meta values are from the same compilation and used only for the
# meta-position node feature.
_SIGMA_PARA = {
    "O-": -0.81, "OH": -0.37, "OR": -0.27,
    "NH3+": +0.60, "NR3+": +0.82, "NO2": +0.78,
    "NH2": -0.66, "NHR": -0.84, "NR2": -0.83,
    "CN": +0.66, "CF3": +0.54, "CONH": +0.36, "COO-": +0.00, "COOH": +0.45,
    "CHO": +0.42, "COR": +0.50, "alkyl": -0.17,
    "SO3-": +0.09, "SO2R": +0.72, "SR": +0.00,
    "ArF": +0.06, "ArCl": +0.23, "ArBr": +0.23, "ArI": +0.18,
}
_SIGMA_META = {  # [v4_29+]
    "O-": -0.47, "OH": +0.12, "OR": +0.12,
    "NH3+": +0.86, "NR3+": +0.88, "NO2": +0.71,
    "NH2": -0.16, "NHR": -0.30, "NR2": -0.16,
    "CN": +0.56, "CF3": +0.43, "CONH": +0.28, "COO-": -0.10, "COOH": +0.37,
    "CHO": +0.35, "COR": +0.38, "alkyl": -0.07,
    "SO3-": +0.05, "SO2R": +0.60, "SR": +0.15,
    "ArF": +0.34, "ArCl": +0.37, "ArBr": +0.39, "ArI": +0.35,
}


def _classify_substituent(mol, nbr) -> str:
    """
    Classify a non-ring substituent atom into a Hammett sigma key (see _SIGMA_PARA).
    Returns None for atoms with no tabulated sigma contribution (H, exotic elements).
    Atom-type based classification avoids SMARTS ordering ambiguity.
    """
    num     = nbr.GetAtomicNum()
    charge  = nbr.GetFormalCharge()
    n_hs    = nbr.GetTotalNumHs()
    nbr_idx = nbr.GetIdx()

    if num == 8:
        if charge == -1: return "O-"
        if n_hs > 0:     return "OH"
        return "OR"
    if num == 7:
        if charge == 1:
            o_count = sum(1 for n in nbr.GetNeighbors() if n.GetAtomicNum() == 8)
            if o_count >= 2:
                return "NO2"
            if n_hs == 0:
                return "NR3+"
            return "NH3+"
        if n_hs == 2:    return "NH2"
        if n_hs == 1:    return "NHR"
        return "NR2"
    if num == 6:
        nbr_nbrs = list(nbr.GetNeighbors())
        has_triple_n = any(
            mol.GetBondBetweenAtoms(nbr_idx, n.GetIdx()).GetBondTypeAsDouble() == 3.0
            and n.GetAtomicNum() == 7
            for n in nbr_nbrs
        )
        carbonyl_o = [
            n for n in nbr_nbrs
            if n.GetAtomicNum() == 8
            and mol.GetBondBetweenAtoms(nbr_idx, n.GetIdx()).GetBondTypeAsDouble() == 2.0
        ]
        n_fluoro = sum(1 for n in nbr_nbrs if n.GetAtomicNum() == 9)
        if has_triple_n:  return "CN"
        if n_fluoro >= 3: return "CF3"
        if carbonyl_o:
            o_count = sum(1 for n in nbr_nbrs if n.GetAtomicNum() == 8)
            n_count = sum(1 for n in nbr_nbrs if n.GetAtomicNum() == 7)
            if n_count:                  return "CONH"
            if o_count >= 2:
                if any(n.GetAtomicNum() == 8 and n.GetFormalCharge() == -1 for n in nbr_nbrs):
                    return "COO-"
                return "COOH"
            if nbr.GetTotalNumHs() > 0:  return "CHO"
            return "COR"
        return "alkyl"
    if num == 16:
        n_ox = sum(1 for n in nbr.GetNeighbors() if n.GetAtomicNum() == 8)
        if n_ox >= 3: return "SO3-"
        if n_ox >= 2: return "SO2R"
        return "SR"
    if num == 9:  return "ArF"
    if num == 17: return "ArCl"
    if num == 35: return "ArBr"
    if num == 53: return "ArI"
    return None


def _sigma_at_ring_atom(mol, ring_atom_idx: int, ring_set: set, position: str = "para") -> float:
    """
    Sum of Hammett sigma for substituents attached to ring_atom_idx that lie
    outside the aromatic ring system.

    position : "para" -> sigma_para table (default). Used by the v4_23 tabular sigma
               features and the ortho/para node-feature columns.
               "meta" -> sigma_meta table [v4_29+], used by the meta node-feature
               column. sigma_meta != sigma_para (e.g. OCH3 is +0.12 vs -0.27).
    sigma reference values: Hansch, Leo & Taft, Chem. Rev. 1991, 91, 165.
    """
    table = _SIGMA_META if position == "meta" else _SIGMA_PARA
    atom  = mol.GetAtomWithIdx(ring_atom_idx)
    total = 0.0
    for nbr in atom.GetNeighbors():
        if nbr.GetIdx() in ring_set:
            continue
        key = _classify_substituent(mol, nbr)
        if key is not None:
            total += table[key]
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
    Sum of Hammett sigma for all substituents on any aromatic ring.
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
                break
    return total


def _compute_reactive_site_sigma_op(mol) -> float:
    """
    Sum of Hammett sigma at ortho + para positions relative to the most reactive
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
    fukui_arr : pre-computed Fukui f- array (length = n_heavy_atoms)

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
