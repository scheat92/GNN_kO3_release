"""Build the locked parent-group folds and audit the released row-level folds.

Run from any directory: python make_parent_splits.py
All identifiers refer to zero-based data rows of data/FullDataset_ready_v4.xlsx.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from recovery_support import recovery_rows
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize as std

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "data" / "FullDataset_ready_v4.xlsx"
WORKBOOK_SHA256 = "800fc60e2154d9cdab1145d8b4c58a724ddee835868a05f7a6bbd7f94ee92df6"
N_FOLDS = 5
SEED = 20261204
ENDPOINT_REVIEW = ROOT / "data" / "endpoint_audit_v2.csv"

# Decisions are keyed to this exact workbook and made before fitting any model.
# Each tuple gives category, retained representative (when applicable), and evidence.
DECISIONS = {
    0: ("redundant_representation", 188, "Same constitution, rate and refs [1,102]; retain explicitly cis record."),
    4: ("unresolved_species_assignment", None, "Rows 4 and 89 assign one rate and ref [4] to neutral and anionic forms."),
    12: ("redundant_representation", 129, "Same charge, constitution, rate and refs [9,102]; retain specified alkene geometry."),
    13: ("redundant_representation", 128, "Same charge, constitution, rate and refs [9,102]; retain specified alkene geometry."),
    55: ("redundant_representation", 54, "Same source, target, full standard InChIKey and species label; alternative proton placement."),
    89: ("unresolved_species_assignment", None, "Rows 4 and 89 assign one rate and ref [4] to neutral and anionic forms."),
    94: ("name_structure_conflict", None, "Manual review specifies net +1 for protonated 2\u2032-deoxycytidine, but the released SMILES encodes +2; neutral row 93 retained."),
    110: ("redundant_representation", 109, "Same source, target, full standard InChIKey and species label; alternative proton placement."),
    155: ("name_structure_conflict", 14, "Acrylic acid anion label paired with an aciclovir-like structure; row 14 supplies acrylate with the same rate and ref [10]."),
    218: ("name_structure_conflict", None, "Flumequine label paired with N(Br)Br; source record cannot establish that this rate belongs to flumequine."),
    244: ("redundant_representation", 22, "Same charged structure and exact target; count once. Source references [7] and [21] differ."),
    339: ("name_structure_conflict", None, "Dichloromethylparaben label paired with one chlorine and one bromine in SMILES."),
    419: ("extrapolated_rate", None, "4-Chloroguaiacolate: ref [77], Table 3, reports 5.7e10 M^-1 s^-1 from pH 2/3 data and pKa 9.5; omitted pending independent confirmation."),
}


def grouped_folds(frame, column):
    """Balance row counts greedily; the outcome column is never read."""
    sizes = frame.groupby(column).size().to_dict()
    def tie_break(key):
        return hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()
    ordered = sorted(sizes, key=lambda key: (-sizes[key], tie_break(key)))
    if len(ordered) < N_FOLDS:
        raise ValueError("More distinct grouping keys are required.")
    counts = [0] * N_FOLDS
    assignments = {}
    for key in ordered:
        fold = min(range(N_FOLDS), key=counts.__getitem__)
        assignments[key] = fold
        counts[fold] += sizes[key]
    folds = frame[column].map(assignments).astype(int)
    if (frame.assign(fold=folds).groupby(column).fold.nunique() != 1).any():
        raise ValueError("Group leakage")
    return folds


def structural_fields(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    parent = std.ChargeParent(mol)
    key = Chem.MolToInchiKey(parent).split("-")[0]
    if len(key) != 14:
        raise ValueError(f"Invalid parent key: {smiles}")
    return {
        "parent_id": key,
        "species_inchikey": Chem.MolToInchiKey(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
        "contains_carbon": any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()),
        "parent_smiles": Chem.MolToSmiles(parent, isomericSmiles=False),
    }


def endpoint_review():
    """Load the source-audited endpoint decisions independently of any fold or predictions."""
    audit = pd.read_csv(ENDPOINT_REVIEW, index_col="row_id", keep_default_na=False)
    if (not audit.index.is_unique or not set(audit.decision).issubset({"exclude", "correct", "retain"})
            or not audit.reason.map(bool).all() or not audit.source_doi.map(bool).all()):
        raise ValueError("Invalid endpoint audit")
    corrected = pd.to_numeric(audit.loc[audit.decision.eq("correct"), "corrected_k"])
    if not np.isfinite(corrected).all() or not (corrected > 0).all():
        raise ValueError("Corrected rate constants must be finite and positive.")
    return audit


def prepare():
    if hashlib.sha256(WORKBOOK.read_bytes()).hexdigest() != WORKBOOK_SHA256:
        raise ValueError("The input workbook has changed; review the row-specific decisions.")
    raw = pd.read_excel(WORKBOOK).rename(columns={"Compound": "compound", "SMILES": "smiles"})
    raw.index.name = "row_id"
    if len(raw) != 432 or raw.isnull().any().any() or not np.isfinite(raw.logk).all():
        raise ValueError("Missing or invalid release records")
    fields = pd.DataFrame(raw.smiles.map(structural_fields).tolist(), index=raw.index)
    audit = raw.join(fields)
    audit["logk_released"] = audit["logk"]
    audit["decision"] = "include"
    audit["representative_row_id"] = pd.array([pd.NA] * len(audit), dtype="Int64")
    audit["reason"] = ""
    for row_id, row in audit.iterrows():
        decision = DECISIONS.get(row_id)
        if decision is None and not row.contains_carbon:
            decision = ("outside_organic_scope", None, "Carbon-free structure outside the organic-solute population.")
        if decision:
            audit.loc[row_id, ["decision", "representative_row_id", "reason"]] = decision
    # Verified against Table 1, DOI 10.1021/acs.est.4c07119, and the source workbook.
    audit.loc[394, "logk"] = np.log10(490.0)
    audit.loc[394, "reason"] = "3-Butyn-1-ol: corrected transcription against 490 M^-1 s^-1 (Table 1, DOI 10.1021/acs.est.4c07119)."
    # Keep resolved input species for modeling, including replicate targets from distinct sources.
    audit.loc[32, "reason"] = audit.loc[398, "reason"] = (
        "Identical represented cinnamate species at distinct reported rates; retained in one parent group."
    )
    # Lock parent memberships using exactly the previous release population before
    # applying the new source-level decisions. Neither labels nor model results enter
    # that allocation. Only the final retained rows enter feature scaling or fitting.
    previous_population = audit.loc[audit.decision.eq("include")].copy()
    for row in endpoint_review().itertuples():
        if row.Index not in previous_population.index:
            raise ValueError(f"Endpoint decision refers to an ineligible source row: {row.Index}")
        reason = f"{row.reason} Source: {row.source_doi}, {row.locator}."
        if row.decision == "exclude":
            audit.loc[row.Index, "decision"] = "source_endpoint_mismatch"
        elif row.decision == "correct":
            audit.loc[row.Index, "logk"] = np.log10(float(row.corrected_k))
        audit.loc[row.Index, "reason"] = (audit.at[row.Index, "reason"] + " " + reason).strip()
    audit["smiles_released"] = audit.smiles.copy()
    for row in recovery_rows().itertuples():
        i = row.Index
        if audit.at[i,"decision"] != "source_endpoint_mismatch" or audit.at[i,"smiles"] != row.original_smiles:
            raise ValueError(f"Unexpected original species or decision at {i}")
        fields = structural_fields(row.corrected_smiles)
        if fields["parent_id"] != audit.at[i,"parent_id"] or fields["formal_charge"] != -1:
            raise ValueError(f"Recovery must preserve the parent and use the source monoanion: {i}")
        for col,value in fields.items():
            audit.at[i,col] = value
        audit.at[i,"smiles"] = row.corrected_smiles
        audit.at[i,"logk"] = np.log10(row.source_k)
        audit.at[i,"decision"] = "include"
        audit.at[i,"reason"] = f"Recovered source monoanion; structure and quantum features recomputed. {row.source_doi}, {row.source_locator}."
    retained = audit.loc[audit.decision.eq("include")].copy()
    retained["outer_fold"] = grouped_folds(previous_population, "parent_id").loc[retained.index]
    representatives = retained.drop_duplicates("parent_id").set_index("parent_id")
    return audit, retained, representatives


def nearest_parents(frame, representatives, fold_column):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fps = {key: gen.GetFingerprint(Chem.MolFromSmiles(smiles))
           for key, smiles in representatives.parent_smiles.items()}
    support = {}
    for fold in range(N_FOLDS):
        train = sorted(frame.loc[frame[fold_column] != fold, "parent_id"].unique())
        queries = sorted(frame.loc[frame[fold_column] == fold, "parent_id"].unique())
        if set(train).intersection(queries):
            raise ValueError(f"Parent overlap in {fold_column}, fold {fold}")
        library = [fps[key] for key in train]
        for query in queries:
            sim = DataStructs.BulkTanimotoSimilarity(fps[query], library)
            index = int(np.argmax(sim))
            support[query] = (train[index], sim[index])
    return [support[key] for key in frame.parent_id]


def overlap_audit(audit, retained):
    tag = "GINE_ImplicitH_Kekule_Multi_v4"
    path = ROOT / "results" / f"results_{tag}" / f"{tag}_Results_Prediction.xlsx"
    pred = pd.read_excel(path)
    # Never reconstruct these historical splits from assumptions about seeds.
    if (set(pred.Dataset) != {"Train", "Test"} or
        not np.allclose(pred.Observed, pred.SampleIdx.map(audit.logk_released), atol=2e-6) or
        not pred.Compound.equals(pred.SampleIdx.map(audit.compound).rename("Compound"))):
        raise ValueError("Legacy fold records no longer match the release workbook.")
    out = []
    for population, ids in [("released", audit.index), ("curated", retained.index)]:
        old = pred[pred.SampleIdx.isin(ids)]
        for (repeat, fold), rows in old.groupby(["Repeat", "Fold"]):
            train = rows.loc[rows.Dataset == "Train", "SampleIdx"]
            test = rows.loc[rows.Dataset == "Test", "SampleIdx"]
            if set(train).intersection(test) or set(train).union(test) != set(ids):
                raise ValueError("Inconsistent legacy train/test membership.")
            train_groups = set(train.map(audit.parent_id))
            test_groups = test.map(audit.parent_id)
            out.append({"population": population, "repeat": repeat, "fold": fold,
                        "test_rows": len(test), "test_parent_groups": test_groups.nunique(),
                        "overlap_parents": len(set(test_groups).intersection(train_groups)),
                        "test_rows_with_training_parent": test_groups.isin(train_groups).sum()})
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "results")
    args = parser.parse_args()
    audit, retained, reps = prepare()
    matches = nearest_parents(retained, reps, "outer_fold")
    retained["parent_nearest_train_id"] = [key for key, _ in matches]
    retained["parent_nearest_train_tanimoto"] = [sim for _, sim in matches]
    overlaps = overlap_audit(audit, retained)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output_dir / "curation_ledger.csv", encoding="utf-8", lineterminator="\n")
    retained.drop(columns=["decision", "reason", "representative_row_id", "contains_carbon"]).to_csv(
        args.output_dir / "split_manifest.csv", encoding="utf-8", lineterminator="\n"
    )
    overlaps.to_csv(args.output_dir / "legacy_parent_overlap.csv", index=False)
    print(f"RDKit {rdBase.rdkitVersion}; input {len(audit)}, retained {len(retained)}, "
          f"parent groups {len(reps)}.")
    print(audit.decision.value_counts().to_string())
    print(retained.groupby("outer_fold").agg(rows=("compound", "size"), parents=("parent_id", "nunique")))
    print(overlaps.groupby("population")[["test_rows", "test_rows_with_training_parent"]].sum())


if __name__ == "__main__":
    main()

