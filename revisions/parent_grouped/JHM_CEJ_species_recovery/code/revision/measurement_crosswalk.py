"""Cross-reference the released kinetic rows with the authors' earlier curation ledger."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]


def compact(name):
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(smiles)
    return Chem.MolToSmiles(mol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, help="Private author archive containing kO3_data_processed_v10.xlsx")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.ledger) as archive:
        sheet = pd.read_excel(BytesIO(archive.read("kO3_data_processed_v10.xlsx")), sheet_name="Sheet1")
    release = pd.read_excel(ROOT / "data/FullDataset_ready_v4.xlsx")
    sheet["name"] = [str(name).strip() + (f" ({state})" if pd.notna(state) else "")
                     for name, state in zip(sheet["chemical compound"], sheet.ionization_state)]
    sheet["key"] = sheet.name.map(compact)
    sheet["structure"] = sheet.SMILES.map(canonical)
    crosswalk = []
    for row_id, record in release.iterrows():
        matches = sheet[(sheet.key == compact(record.Compound)) & (sheet.structure == canonical(record.SMILES))]
        if len(matches) > 1:
            matches = matches[matches.name == record.Compound]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous ledger link for row {row_id}: {record.Compound}")
        idx = matches.index[0]
        source = matches.iloc[0]
        crosswalk.append(dict(row_id=row_id, compound=record.Compound, source_excel_row=int(idx)+2,
                              source_label=source.Source, source_record=source.Index,
                              original_kinetic_reference_ids=source.Ref, source_pH=source.pH,
                              source_pKa=source.pKa, source_pKa_reference_ids=source.pKa_source,
                              release_logk=record.logk, ledger_logk=source.logk,
                              ledger_k_M_inv_s_inv=source.kO3,
                              source_target_agrees=bool(np.isclose(record.logk,source.logk,rtol=0,atol=1e-8))))
    result = pd.DataFrame(crosswalk)
    if result.source_excel_row.nunique() != len(release):
        raise ValueError("Non-bijective ledger match")
    result.to_csv(args.out/"measurement_crosswalk.csv", index=False)
    text = sheet["References (k_O3)"].dropna().astype(str)
    pd.DataFrame({"source_ledger_kinetic_reference": text}).to_csv(args.out/"ledger_kinetic_references.csv", index=False)
    print("Matched", len(result), "rows;", int(result.source_target_agrees.sum()), "targets agree.")


if __name__ == "__main__":
    main()

