"""Test the two N-alkyl isothiazolinones in Rath et al., Table 7 (entries 6-9).

The external set is fixed by chemical subclass and publication, using all reported
conditions. Each compound has one neutral form over the tested range and thus
one model prediction shared by the two pH observations.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import external_ph as external

ASSET = external.ROOT / "data/external_biocide_quantum.json"
DOI = "10.1016/j.watres.2025.124649"
CASES = {
    "MIT": {"smiles": ("CN1C(=O)C=CS1",), "parent": "BEGLCMHJXHIJLR",
            "observations": [(7.0, 190.0, 10.0, 6), (2.0, 180.0, 10.0, 7)]},
    "OIT": {"smiles": ("CCCCCCCCN1C(=O)C=CS1",), "parent": "JPMIIZHYYWMHDT",
            "observations": [(7.0, 170.0, 10.0, 8), (2.0, 170.0, 10.0, 9)]},
}


def prepare(xtb):
    species = []
    with tempfile.TemporaryDirectory() as directory:
        for name, case in CASES.items():
            smiles = case["smiles"][0]
            xyz = external.xyz_from_smiles(smiles, Path(directory)).splitlines()
            xyz[1] = name + " neutral"
            geometry = "\n".join(xyz) + "\n"
            h, f = external.quantum(xtb, geometry, smiles)
            species.append(dict(compound=name, state="neutral", smiles=smiles, homo_eV=h,
                                fukui_minus_heavy=f.tolist(), xyz=geometry))
    ASSET.write_text(json.dumps({"species": species}, indent=2) + "\n", encoding="utf-8")


def score():
    data = json.loads(ASSET.read_text(encoding="utf-8"))["species"]
    estimates = external.score_species(data, CASES, "external_biocide")
    estimates = estimates.groupby(["compound", "model"]).predicted_logk.mean()
    rows = []
    for (compound, model), estimate in estimates.items():
        for ph, observed, uncertainty, entry in CASES[compound]["observations"]:
            rows.append(dict(compound=compound, parent_id=CASES[compound]["parent"], model=model,
                             pH=ph, speciation="single neutral N-alkylated form", predicted_logk=estimate,
                             kapp_pred=10.0**estimate, published_kapp=observed,
                             published_plus_minus=uncertainty, log10_error=estimate-np.log10(observed),
                             kinetic_source=DOI, table_entry=entry))
    external.training.write_csv(pd.DataFrame(rows), external.RESULTS / "external_biocide_validation.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-quantum", type=Path, metavar="XTB")
    actions.add_argument("--replay-quantum", type=Path, metavar="XTB")
    args = parser.parse_args()
    if args.prepare_quantum:
        prepare(args.prepare_quantum.resolve())
    elif args.replay_quantum:
        external.replay_quantum(args.replay_quantum.resolve(), asset=ASSET)
    else:
        score()


if __name__ == "__main__":
    main()

