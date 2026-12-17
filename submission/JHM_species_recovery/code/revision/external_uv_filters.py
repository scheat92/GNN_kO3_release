"""Frozen-fold predictions for all three UV filters in Hopkins et al., JHM (2017).

The paper reports four species-specific aqueous rates. Oxybenzone species rates
were obtained from pH-resolved experiments. Keep the two states within one parent.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


import external_ph as ext

ROOT = ext.ROOT
RESULTS = ext.RESULTS
ASSET = ROOT / "data/external_uv_quantum.json"
DOI = "10.1016/j.jhazmat.2017.05.016"
# The complete study panel and reported kinetic species were locked before scoring.
PANEL = [
    ("octinoxate", "neutral", "CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1", "YBGZDTIWKVFICR", 52500.0),
    ("octocrylene", "neutral", "CCCCC(CC)COC(=O)C(C#N)=C(c1ccccc1)c1ccccc1", "FMJSMJQBSVNSBF", 1.58),
    ("oxybenzone", "neutral", "COc1ccc(C(=O)c2ccccc2)c(O)c1", "DXGLGDHPHMLXJC", 380.0),
    ("oxybenzone", "anion", "COc1ccc(C(=O)c2ccccc2)c([O-])c1", "DXGLGDHPHMLXJC", 1510000.0),
]


def check_panel():
    expected = {s[3] for s in PANEL}
    for filename in ("curation_ledger.csv", "split_manifest.csv"):
        data = pd.read_csv(RESULTS / filename)
        if expected.intersection(data.parent_id.dropna()):
            raise ValueError(f"UV-filter parent present in {filename}")
    references = (RESULTS / "ledger_kinetic_references.csv").read_text(encoding="utf-8").casefold()
    if DOI in references or "hopkins" in references or "snowberger" in references:
        raise ValueError("Check for overlap with the study's recorded references")
    for _, _, smiles, key, _ in PANEL:
        if ext.structural_fields(smiles)["parent_id"] != key:
            raise ValueError(f"Incorrect parent structure: {smiles}")


def prepare(xtb):
    species = []
    with tempfile.TemporaryDirectory() as temp:
        for name, state, smiles, _, _ in PANEL:
            xyz = ext.xyz_from_smiles(smiles, Path(temp))
            lines = xyz.splitlines()
            lines[1] = f"{name} {state}"
            xyz = "\n".join(lines) + "\n"
            homo, fukui = ext.quantum(xtb, xyz, smiles)
            species.append(dict(compound=name, state=state, smiles=smiles, homo_eV=homo,
                                fukui_minus_heavy=fukui.tolist(), xyz=xyz))
    ASSET.write_text(json.dumps(species, indent=2) + "\n", encoding="utf-8")


def archived():
    species = json.loads(ASSET.read_text(encoding="utf-8"))
    if [(r["compound"], r["state"], r["smiles"]) for r in species] != [s[:3] for s in PANEL]:
        raise ValueError("Archived UV inputs disagree with the prespecified cases")
    return species


def replay(xtb):
    for entry in archived():
        h, f = ext.quantum(xtb, entry["xyz"], entry["smiles"])
        if abs(h-entry["homo_eV"]) > 0.001 or max(abs(f-entry["fukui_minus_heavy"])) > 0.0001:
            raise ValueError("UV quantum replay exceeded release tolerance")


def score():
    cases = {}
    for name, state, smiles, key, measured in PANEL:
        case = cases.setdefault(name, {"parent": key, "smiles": []})
        case["smiles"].append(smiles)
    raw = ext.score_species(archived(), cases, "external_uv")
    if len(raw) != 80 or not np.isfinite(raw.predicted_logk).all():
        raise ValueError("Incomplete UV-panel inference")
    targets = pd.DataFrame(PANEL, columns=["compound", "state", "smiles", "parent_id", "published_k"])
    paired = raw.merge(targets, on=["compound", "state"], validate="many_to_one")
    keys = ["compound", "state", "parent_id", "model", "published_k"]
    means = paired.groupby(keys, sort=False).predicted_logk.mean().reset_index()
    means["predicted_k"] = 10**means.predicted_logk
    means["log10_error"] = means.predicted_logk-np.log10(means.published_k)
    means["kinetic_doi"] = DOI
    ext.training.write_csv(means, RESULTS / "external_uv_predictions.csv")
    print(means.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-quantum", type=Path)
    group.add_argument("--replay-quantum", type=Path)
    args = parser.parse_args()
    check_panel()
    if args.prepare_quantum:
        prepare(args.prepare_quantum.resolve())
    elif args.replay_quantum:
        replay(args.replay_quantum.resolve())
    else:
        score()
