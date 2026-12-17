"""Prepare or replay corrected features for source-confirmed carboxylate species."""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

import external_ph as ext
from recovery_support import DATA, QUANTUM, RECORDS

# Units M^-1 s^-1. Pryor Tables II/III report kB of the free amine.
# Inclusion is limited to singly deprotonated monocarboxylic substrates with one
# free amine and an unambiguous state for the reported k. Geometry and all
# atom-dependent features change with the corrected graph's formal charge.
SOURCE = [
    (166, "Asparagine", 42000, "II"), (220, "Glutamine", 26000, "II"),
    (223, "Glycine", 208000, "II"), (231, "Isoleucine", 56000, "II"),
    (234, "Leucine", 53000, "II"), (263, "N-α-Acetyllysine", 103000, "III"),
    (264, "N-ϵ-Acetyllysine", 24000, "III"), (273, "Phenylalanine", 382000, "II"),
    (275, "Proline", 4300000, "II"), (284, "Serine", 129000, "II"),
    (292, "Threonine", 45000, "II"), (311, "Valine", 68000, "II"),
    (208, "Enrofloxacin", 780000, "Dodd"),
]


def prepare(xtb):
    release = pd.read_excel(DATA / "FullDataset_ready_v4.xlsx")
    records = []
    features = []
    QUANTUM.parent.mkdir(exist_ok=True)
    acid = Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for i, compound, k, table in sorted(SOURCE):
            row = release.iloc[i]
            if row.Compound.strip() != compound or abs(np.log10(k)-row.logk) > 0.01:
                raise ValueError(f"Source-row name or target inconsistent: {i}: {row.Compound}")
            mol = Chem.MolFromSmiles(row.SMILES)
            hits = mol.GetSubstructMatches(acid)
            if len(hits) != 1 or Chem.GetFormalCharge(mol) != 0:
                raise ValueError(f"Expected exactly one undissociated acid: {i}")
            atom = mol.GetAtomWithIdx(hits[0][-1])
            atom.SetFormalCharge(-1)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol, canonical=False)
            prior = ext.structural_fields(row.SMILES)
            corrected = ext.structural_fields(smiles)
            if prior["parent_id"] != corrected["parent_id"] or corrected["formal_charge"] != -1:
                raise ValueError(f"Wrong parent/charge at {i}")
            ext.structure(smiles, folder / "prepared.sdf")
            (QUANTUM.parent / f"species_{i}.sdf").write_bytes((folder / "prepared.sdf").read_bytes())
            xyz = ext.xyz_from_smiles(smiles, folder)
            lines = xyz.splitlines()
            lines[1] = f"corrected row {i}, charge -1"
            xyz = "\n".join(lines) + "\n"
            h, f = ext.quantum(xtb, xyz, smiles)
            if not np.isfinite(h) or not np.all(np.isfinite(f)):
                raise ValueError(f"Nonfinite electronic input for {i}")
            features.append(dict(row_id=i, smiles=smiles, xyz=xyz, homo_eV=h, fukui_minus_heavy=f.tolist()))
            doi = "10.1021/es051369x" if table=="Dodd" else "10.1021/ja00335a038"
            locator = ("Dodd et al., reproduced Table 4, printed p.170, EF, deprotonated species"
                       if table=="Dodd" else f"Pryor et al., Table {table}, kB column; kinetic scheme Fig. 1")
            records.append(dict(row_id=i,compound=compound,original_smiles=row.SMILES,corrected_smiles=smiles,
                                parent_id=prior["parent_id"],original_charge=0,corrected_charge=-1,
                                release_k=10**row.logk,source_k=k,source_doi=doi,source_locator=locator,
                                endpoint="source-reported species rate inferred from speciation-resolved kinetics"))
    pd.DataFrame(records).to_csv(RECORDS,index=False,encoding="utf-8",lineterminator="\n")
    QUANTUM.write_text(json.dumps(features,indent=2)+"\n",encoding="utf-8")


def replay(xtb):
    for rec in json.loads(QUANTUM.read_text(encoding="utf-8")):
        h,f=ext.quantum(xtb,rec["xyz"],rec["smiles"])
        if abs(h-rec["homo_eV"])>0.001 or np.max(np.abs(f-rec["fukui_minus_heavy"]))>0.0001:
            raise ValueError(f"Replay failed for {rec['row_id']}")
    print("Replayed all 13 corrected structures.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xtb",type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    (replay if args.replay else prepare)(args.xtb.resolve())
