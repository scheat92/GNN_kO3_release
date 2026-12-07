"""
fg_profiler.py
FG detection for kO3 interpretability analysis.
Based on FG_SMARTS_RULEBOOK_v4_13_v2.md (v0.4-draft, rulebook_v3).

Detection mode: each SMARTS runs independently, overlapping matches allowed.
Use this module for per-compound FG profiling; not for graph node assignment.

Changelog v0.4-rulebook_v3
---------------------------
- FG30 Pyrrole_like added (Tier B): 5-membered aromatic ring with NH.
  Catches pyrrole and unsubstituted pyrrole rings not captured by the
  existing Furan_like (FG24) or Indole_like (FG23) entries.
  SMARTS: [nH;r5;+0]
- FG14 renamed ElectronRich_HetAryl_N_fallback → HetAryl_N_fallback
  (removed the misleading "ElectronRich" qualifier; this is a catch-all
  for any non-H aromatic N not covered by more specific entries, including
  electron-deficient cases such as pyrimidine).

Changelog v0.5-rulebook_v4
---------------------------
- FG12 Thioether_Sulfide SMARTS gained `!a` (non-aromatic guard):
  [#16X2;!$([#16](=O)=O)] → [#16X2;!a;!$([#16](=O)=O)]
  Aromatic ring sulfur (thiophene/thiazole/benzothiophene/…) was being
  matched as an aliphatic thioether and diverted to the "Aliphatic S"
  cohort; it now falls through to FG08, so S-heteroaromatics reach the
  Heteroaromatic cohort. Genuine R-S-R thioethers still match.
- FG31 6MR_Pyranone_like added (Tier E): 6-membered aromatic ring with an
  aromatic O or S NOT directly bonded to a ring carbonyl.
  SMARTS: [#8,#16;a;r6;!$([#8,#16]~[#6]=[OX1])]. Keeps pyrylium/thiopyrylium
  and gamma-pyrones (chromone, flavone); excludes alpha-pyrone/coumarin
  lactones (oxo-pseudoaromatics) which fall to "Others". FG24 (Furan_like)
  remains 5-membered-O only.
- FG08 5MR_Thiazole_like: each ring position gained ;!$([#6]=[OX1]) so a
  5-membered ring bearing a RING carbonyl (cyclic carbonate/lactone/lactam,
  e.g. vinylene carbonate) no longer matches and falls to "Others". Genuine
  5MR heteroaromatics, incl. those with an EXOCYCLIC carbonyl substituent
  (thiazole-4-carboxamide) and caffeine's imidazole, are retained.
  Consistent with the FG14/FG31 oxo-pseudoaromatic exclusions.
- FG14 HetAryl_N_fallback SMARTS relaxed to charge/H-agnostic aromatic N
  but EXCLUDING lactam N: [nH0;+0] -> [n;!$(n~[#6]=[OX1])]. Captures any
  aromatic ring nitrogen regardless of protonation/charge (pyridinium [nH+],
  aromatic N-anions [n-], pyrrole NH) so heteroaromatics are classified
  consistently across protonation states, while excluding cyclic-diamide
  lactam N (uracil/thymine/pyridone), whose ring aromaticity is contested and
  whose ozone reactivity is C=C-driven, not heteroaromatic-pi-driven. Genuine
  heteroaromatics that also bear a ring C=O are retained via their other rings
  (caffeine via imidazole FG09; flumequine/quinolone via FG11). Aliphatic N
  unaffected (lowercase n = aromatic only).
"""

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

RULEBOOK_VERSION = "v0.5-rulebook_v4"

# FG_ID -> (name, SMARTS, tier)
# Entries listed in priority order per rulebook §4 (informational; detection mode ignores priority).
FG_DICT = {
    1:  ("Phenol",                          "[c][OX2H]",                                                                     "A"),
    28: ("Nitro",                           "[N+](=O)[O-]",                                                                  "D"),
    2:  ("Phenoxide",                       "[c][O-]",                                                                       "A"),
    3:  ("Arylamine_PriSec",                "[c][NX3;H1,H2;!$(N-C=O)]",                                                     "A"),
    4:  ("Arylamine_Tert",                  "[c][NX3;H0;!$(N-C=O);!$([N+])]",                                               "A"),
    5:  ("Alkylamine_PriSec",               "[NX3;H1,H2;!$(N-C=O);!$([N]-[a])]",                                            "B"),
    6:  ("Alkylamine_Tert",                 "[NX3;H0;!$(N-C=O);!$([N]-[a]);!$([N+])]",                                      "B"),
    23: ("Indole_like",                     "[n;r5]1ccc2ccccc12",                                                            "A"),
    13: ("Thiol",                           "[#16X2H]",                                                                      "A"),
    12: ("Thioether_Sulfide",               "[#16X2;!a;!$([#16](=O)=O)]",                                                   "B"),
    15: ("Alkene",                          "[CX3]=[CX3]",                                                                   "B"),
    24: ("Furan_like",                      "o1cccc1",                                                                       "B"),
    30: ("Pyrrole_like",                    "[nH;r5;+0]",                                                                    "B"),
    25: ("Aryl_Alkoxy",                     "[c][OD2][#6;!$(C=O)]",                                                         "B"),
    27: ("Amide",                           "[CX3](=[OX1])[NX3]",                                                           "D"),
    29: ("Carboxylic_Acid_Neutral",         "[CX3](=O)[OX2H1]",                                                             "D"),
    18: ("Carboxylate",                     "[CX3](=O)[O-]",                                                                 "D"),
    17: ("Carbonyl_Generic",                "[CX3]=[OX1]",                                                                   "D"),
    19: ("Alcohol_Aliphatic",               "[CX4][OX2H]",                                                                   "D"),
    20: ("Ether",                           "[OD2]([#6])[#6]",                                                               "D"),
    21: ("Halogenated_C",                   "[#6][F,Cl,Br,I]",                                                               "D"),
    11: ("Electrodeficient_HetAryl_N",      "[nH0;+0;$([n]1cccc1),$([n]1ccccc1),$([n]1ncccc1),$([n]1ccncc1)]",             "D"),
    8:  ("5MR_Thiazole_like",               "[c,n,s;!$([#6]=[OX1])]1[n,s,o,c;!$([#6]=[OX1])][c,n,s,o;!$([#6]=[OX1])][c,n,s,o;!$([#6]=[OX1])][s,n,o,c;!$([#6]=[OX1])]1", "E"),
    9:  ("5MR_Imidazole_like",              "n1c[nH0]cc1",                                                                   "E"),
    10: ("5MR_Oxazole_like",                "o1cncc1",                                                                       "E"),
    7:  ("Aniline_like_fallback",           "[NX3;!$(N-C=O);!$([N+])]",                                                     "E"),
    14: ("HetAryl_N_fallback",              "[n;!$(n~[#6]=[OX1])]",                                                          "E"),
    31: ("6MR_Pyranone_like",               "[#8,#16;a;r6;!$([#8,#16]~[#6]=[OX1])]",                                          "E"),
    26: ("Polycyclic_Aromatic",             "c1ccc2ccccc2c1",                                                                "C"),
    16: ("Aromatic_C_fallback",             "[c]",                                                                           "D"),
}

FG_TIER_MAP = {fg_id: tier for fg_id, (_, _, tier) in FG_DICT.items()}
FG_NAME_MAP = {fg_id: name for fg_id, (name, _, _) in FG_DICT.items()}
REACTIVE_TIERS = {"A", "B", "C"}

# Pre-compile all SMARTS at import time
_COMPILED: dict = {}
for _fg_id, (_name, _smarts, _tier) in FG_DICT.items():
    _patt = Chem.MolFromSmarts(_smarts)
    if _patt is None:
        raise ValueError(f"Invalid SMARTS for FG{_fg_id:02d} ({_name}): {_smarts}")
    _COMPILED[_fg_id] = _patt


def profile_smiles(smiles: str) -> dict:
    """
    Detection-mode FG profile for a single SMILES string.

    Returns:
        fg_counts       : {FG_ID: int}  raw match count per FG type (0 = not detected)
        detected_fg_ids : sorted list of FG_IDs with count >= 1
        reactive_fg_ids : subset of detected_fg_ids with Tier A, B, or C
        tier_counts     : {"A": int, "B": int, "C": int, "D": int, "E": int}
                          sum of raw match counts per tier (not unique atoms)
        error           : str, present only if RDKit could not parse the SMILES
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "fg_counts": {fg_id: 0 for fg_id in FG_DICT},
            "detected_fg_ids": [],
            "reactive_fg_ids": [],
            "tier_counts": {t: 0 for t in "ABCDE"},
            "error": f"RDKit parse failed: {smiles}",
        }

    fg_counts = {fg_id: len(mol.GetSubstructMatches(patt)) for fg_id, patt in _COMPILED.items()}

    detected = sorted(fg_id for fg_id, cnt in fg_counts.items() if cnt > 0)
    reactive = [fg_id for fg_id in detected if FG_TIER_MAP[fg_id] in REACTIVE_TIERS]

    tier_counts = {t: 0 for t in "ABCDE"}
    for fg_id in detected:
        tier_counts[FG_TIER_MAP[fg_id]] += fg_counts[fg_id]

    return {
        "fg_counts": fg_counts,
        "detected_fg_ids": detected,
        "reactive_fg_ids": reactive,
        "tier_counts": tier_counts,
    }


def build_fg_wide_df(compounds, smiles_list):
    """
    Build a wide DataFrame: one row per compound, one column per FG_ID (raw count).
    Also includes tier summary columns.

    Args:
        compounds  : list of compound names (length N)
        smiles_list: list of SMILES strings (length N)

    Returns:
        pd.DataFrame with columns:
            Compound, SMILES,
            detected_FG_ids, reactive_FG_ids,
            tier_A_count, tier_B_count, tier_C_count, tier_D_count, tier_E_count,
            FG01_Phenol, FG02_Phenoxide, ... (one per FG in FG_DICT, sorted by FG_ID)
    """
    import pandas as pd

    sorted_fg_ids = sorted(FG_DICT.keys())
    records = []
    for compound, smiles in zip(compounds, smiles_list):
        prof = profile_smiles(str(smiles))
        row = {
            "Compound": compound,
            "SMILES": smiles,
            "detected_FG_ids": str(prof["detected_fg_ids"]),
            "reactive_FG_ids": str(prof["reactive_fg_ids"]),
            "tier_A_count": prof["tier_counts"]["A"],
            "tier_B_count": prof["tier_counts"]["B"],
            "tier_C_count": prof["tier_counts"]["C"],
            "tier_D_count": prof["tier_counts"]["D"],
            "tier_E_count": prof["tier_counts"]["E"],
        }
        for fg_id in sorted_fg_ids:
            col = f"FG{fg_id:02d}_{FG_NAME_MAP[fg_id]}"
            row[col] = prof["fg_counts"].get(fg_id, 0)
        records.append(row)
    return pd.DataFrame(records)
