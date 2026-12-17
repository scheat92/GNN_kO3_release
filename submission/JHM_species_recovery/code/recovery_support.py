"""Species and graph overlays for the separate, source-corrected cohort."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
RECORDS = DATA / "recovered_species.csv"
QUANTUM = DATA / "species_recovery_features" / "quantum.json"


def recovery_rows():
    rows = pd.read_csv(RECORDS, index_col="row_id")
    if len(rows) != 13 or not rows.index.is_unique or not rows.corrected_smiles.is_unique:
        raise ValueError("Inconsistent species-recovery table")
    return rows


def recovered_assets(assets, sdfs, homo=None, fukui=None):
    rows = recovery_rows()
    features = json.loads(QUANTUM.read_text(encoding="utf-8"))
    if {r["row_id"] for r in features} != set(rows.index):
        raise ValueError("Incomplete quantum inputs for recovered species")
    extended = assets.copy()
    for rec in features:
        ind = int(rec["row_id"])
        row = rows.loc[ind]
        asset_id = 100000 + ind
        if rec["smiles"] != row.corrected_smiles or row.corrected_smiles in assets.index or asset_id in sdfs:
            raise ValueError("Conflicting recovered species asset")
        extended.loc[row.corrected_smiles, "DatasetIdx"] = asset_id
        sdfs[asset_id] = QUANTUM.parent / f"species_{ind}.sdf"
        if homo is not None:
            homo[asset_id] = float(rec["homo_eV"])
            fukui[asset_id] = np.asarray(rec["fukui_minus_heavy"], dtype=float)
    return extended
