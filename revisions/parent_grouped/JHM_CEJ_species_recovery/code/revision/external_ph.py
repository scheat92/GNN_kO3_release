"""Generate and score two previously unseen parents at the five pH values of Pryor et al., Table IV.

python revision/external_ph.py --prepare-quantum /path/to/xtb
python revision/external_ph.py

The second command uses the shipped charge-aware GFN2-xTB inputs, fixed model
checkpoints and training scalers. The first regenerates quantum descriptors and
checks them against seven released reference structures. Use --replay-quantum
to verify the archived external geometries directly with xTB.
"""
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_parent_gine as training
from make_parent_splits import structural_fields
from openbabel import pybel
from project_paths import (DATASET2_V3_ASSET_MANIFEST_XLSX, DATASET2_V3_FUKUI_BY_INDEX_PKL,
                           HOMO_DATASET2_V3_BY_INDEX_PKL)

RESULTS = ROOT.parent / "results"
ASSET = ROOT / "data/external_ph_quantum.json"
SOURCE = "10.1021/ja00335a038, Table IV"
CASES = {
    "N-acetylglycine": {
        "smiles": ("CC(=O)NCC(=O)O", "CC(=O)NCC(=O)[O-]"),
        "parent": "OKJIRPAQVSHGFK",
        "pka": 3.670,
        "pka_source": "King (1957), Table V, 25 C; 10.1021/ja01580a013",
        "observations": [(3.7, 0.3, 0.1), (6.5, 1.7, 0.2)],
    },
    "N-acetyl-L-serine": {
        "smiles": ("CC(=O)N[C@@H](CO)C(=O)O", "CC(=O)N[C@@H](CO)C(=O)[O-]"),
        "parent": "JJIHLJJYMXLCOY",
        "pka": 3.61,
        "pka_source": "HMDB0002931, ChemAxon-predicted strongest acidic pKa; https://hmdb.ca/metabolites/HMDB0002931",
        "observations": [(5.7, 1.5, 0.1), (6.3, 5.8, 0.5), (6.8, 13.5, 0.5)],
    },
}
# Neutral and ionic reference inputs include the same carboxamide/carboxylate
# functionality as the external molecules. No ozone rate is used in QC.
REFERENCE_IDS = (3, 70, 71, 166, 167, 172, 275)


def structure(smiles, path):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    Chem.MolToMolFile(mol, str(path))
    restored = Chem.MolFromMolFile(str(path))
    if restored is None or Chem.MolToSmiles(mol) != Chem.MolToSmiles(restored):
        raise ValueError("The 2D structure failed the identity or stereochemistry check.")
    return mol


def xyz_from_smiles(smiles, folder):
    sdf = folder / "structure.sdf"
    mol = structure(smiles, sdf)
    obmol = next(pybel.readfile("sdf", str(sdf)))
    parameters = Path(os.environ.get("BABEL_DATADIR", ""))
    if not all((parameters / name).is_file() for name in ("ring-fragments.txt", "mmff94.ff")):
        raise RuntimeError("Set BABEL_DATADIR to the Open Babel directory containing ring-fragments.txt and mmff94.ff.")
    force_field = pybel.ob.OBForceField.FindForceField("mmff94")
    if not force_field or not force_field.Setup(obmol.OBMol):
        raise ValueError("MMFF94 parameter setup failed for this structure.")
    obmol.make3D(forcefield="mmff94", steps=500)
    xyz = obmol.write("xyz")
    elements = [line.split()[0] for line in xyz.splitlines()[2:] if line.strip()]
    if elements != [a.GetSymbol() for a in mol.GetAtoms()] + ["H"] * (len(elements) - mol.GetNumAtoms()):
        raise ValueError("Heavy atoms do not occupy their expected SDF positions.")
    return xyz


def quantum(xtb, xyz, smiles):
    mol = Chem.MolFromSmiles(smiles)
    charge = Chem.GetFormalCharge(mol)
    n_atoms = int(xyz.splitlines()[0])
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if (xtb.parents[1] / "share/xtb").is_dir():
        environment["XTBPATH"] = str(xtb.parents[1] / "share/xtb")
    populations = []
    for delta in (0, 1):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "mol.xyz").write_text(xyz, encoding="ascii")
            run = subprocess.run([str(xtb), "mol.xyz", "--gfn", "2", "--chrg", str(charge + delta),
                                  "--uhf", str(delta), "--pop", "--norestart", "--parallel", "1"],
                                 cwd=directory, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=120, env=environment, check=True)
            if "normal termination of xtb" not in (run.stdout + run.stderr).lower():
                raise RuntimeError("xTB calculation failed to terminate normally.")
            partial = np.loadtxt(directory / "charges")
            if len(partial) != n_atoms or abs(sum(partial) - charge - delta) > 0.0001:
                raise ValueError("Invalid xTB atomic charges or total charge.")
            populations.append(partial)
            if delta == 0:
                homo = float(next(l for l in run.stdout.splitlines() if "(HOMO)" in l).split()[-2])
    return homo, (populations[1] - populations[0])[:mol.GetNumHeavyAtoms()]


def prepare_quantum(xtb):
    records = pd.read_excel(DATASET2_V3_ASSET_MANIFEST_XLSX).set_index("DatasetIdx")
    with open(DATASET2_V3_FUKUI_BY_INDEX_PKL, "rb") as handle:
        fukui = pickle.load(handle)
    with open(HOMO_DATASET2_V3_BY_INDEX_PKL, "rb") as handle:
        homo = pickle.load(handle)
    qc = []
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for idx in REFERENCE_IDS:
            smiles = records.loc[idx, "SMILES"]
            h, f = quantum(xtb, xyz_from_smiles(smiles, folder), smiles)
            max_f = np.max(np.abs(f - fukui[idx]))
            qc.append(dict(asset_id=idx, compound=records.loc[idx, "Compound"], archived_homo_eV=homo[idx],
                           replay_homo_eV=h, absolute_homo_error_eV=abs(h - homo[idx]),
                           max_absolute_atom_fukui_error=float(max_f)))
        quality = pd.DataFrame(qc)
        if max(quality.absolute_homo_error_eV) > 0.02 or max(quality.max_absolute_atom_fukui_error) > 0.002:
            raise ValueError("xTB/Open Babel reference features outside release tolerance.")
        species = []
        for name, case in CASES.items():
            for state, smiles in zip(("neutral", "anion"), case["smiles"]):
                xyz = xyz_from_smiles(smiles, folder)
                # Open Babel adds the temporary filename on line two. Store a stable label.
                lines = xyz.splitlines()
                lines[1] = f"{name} {state}"
                xyz = "\n".join(lines) + "\n"
                h, f = quantum(xtb, xyz, smiles)
                species.append(dict(compound=name, state=state, smiles=smiles, homo_eV=h,
                                    fukui_minus_heavy=f.tolist(), xyz=xyz))
    version_output = subprocess.run([str(xtb), "--version"], capture_output=True, text=True, errors="replace")
    version = next(s.strip(" |") for s in version_output.stdout.splitlines() if "xtb version" in s.lower())
    ASSET.write_text(json.dumps(dict(xtb_version=version, species=species), indent=2) + "\n", encoding="utf-8")
    training.write_csv(quality, RESULTS / "external_ph_quantum_qc.csv")


def replay_quantum(xtb, asset=ASSET):
    for species in json.loads(asset.read_text(encoding="utf-8"))["species"]:
        h, f = quantum(xtb, species["xyz"], species["smiles"])
        if abs(h - species["homo_eV"]) > 0.001 or max(abs(f - species["fukui_minus_heavy"])) > 0.0001:
            raise ValueError("Replayed quantum inputs differ from the archived values.")


def species_graph(record, directory, expected_parent=None):
    folder = Path(directory)
    sdf = folder / "structure.sdf"
    mol = structure(record["smiles"], sdf)
    numbers, edges, edge_attr, obmol = training.read_sdf_graph(str(sdf))
    if numbers != [a.GetAtomicNum() for a in mol.GetAtoms()]:
        raise ValueError("External graph has an incompatible atom ordering.")
    if record["state"] == "neutral" and record["compound"] == "N-acetyl-L-serine":
        if Chem.MolToInchiKey(mol) != "JJIHLJJYMXLCOY-BYPYZUCNSA-N":
            raise ValueError("Expected N-acetyl-L-serine stereochemistry.")
    parent = structural_fields(record["smiles"])["parent_id"]
    if parent != (expected_parent or CASES[record["compound"]]["parent"]):
        raise ValueError("Parent or structure mismatch.")
    f = np.asarray(record["fukui_minus_heavy"], dtype=float)
    if f.shape != (len(numbers),):
        raise ValueError("Fukui vector has a different heavy-atom count.")
    node = training.get_atom_features_raw(numbers, obmol, f, str(sdf))
    tab = training.compute_tabular_features_v23(record["smiles"], record["homo_eV"], f)
    if node.shape != (len(numbers), 19) or len(tab) != 9 or not np.isfinite(node).all() or not np.isfinite(tab).all():
        raise ValueError("Incomplete external inputs.")
    return Data(x=torch.tensor(node, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
                edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
                tabular=torch.tensor([tab], dtype=torch.float32))


def score_species(archived, cases, prefix):
    """Apply every frozen GINE to a designated external panel after verifying identity and split hashes."""
    torch.set_num_threads(1)
    if not np.isclose(pybel.readstring("smi", "CCO").calcdesc(["TPSA"])["TPSA"], 20.23, atol=0.05):
        raise RuntimeError("Open Babel TPSA data are missing.")
    # Check the complete original curation ledger as well as the folds actually fitted.
    parents = {case["parent"] for case in cases.values()}
    for filename in ("curation_ledger.csv", "split_manifest.csv"):
        cohort = pd.read_csv(RESULTS / filename)
        if parents & set(cohort.parent_id.dropna()):
            raise ValueError("An external parent appears in the original or model cohort.")
    manifest = RESULTS / "split_manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    expected = [(name, state, smiles) for name, case in cases.items()
                for state, smiles in zip(("neutral", "anion"), case["smiles"])]
    if [(r["compound"], r["state"], r["smiles"]) for r in archived] != expected:
        raise ValueError("Unexpected archived species.")
    with tempfile.TemporaryDirectory() as folder:
        graphs = [species_graph(rec, folder, expected_parent=cases[rec["compound"]]["parent"]) for rec in archived]
    descriptor_rows = []
    for entry, graph in zip(archived, graphs):
        row = {k: entry[k] for k in ("compound", "state", "smiles")}
        row.update(zip(training.TABULAR_FEATURE_NAMES_V23, graph.tabular.flatten().tolist()))
        descriptor_rows.append(row)
    training.write_csv(pd.DataFrame(descriptor_rows), RESULTS / f"{prefix}_species_inputs.csv")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    training_fps = {r.parent_id: morgan.GetFingerprint(Chem.MolFromSmiles(r.parent_smiles))
                    for r in cohort.assign(parent_smiles=cohort.smiles.map(lambda x: structural_fields(x)["parent_smiles"])).drop_duplicates("parent_id").itertuples()}
    external_fps = {name: morgan.GetFingerprint(Chem.MolFromSmiles(structural_fields(case["smiles"][0])["parent_smiles"]))
                    for name, case in cases.items()}
    predictions = []
    for fold in range(5):
        expected_train = set(cohort.loc[cohort.outer_fold != fold, "row_id"])
        train_parents = sorted(set(cohort.loc[cohort.outer_fold != fold, "parent_id"]))
        library = [training_fps[key] for key in train_parents]
        nearest = {}
        for compound, query in external_fps.items():
            sim = DataStructs.BulkTanimotoSimilarity(query, library)
            index = int(np.argmax(sim))
            nearest[compound] = (train_parents[index], sim[index])
        for name in ("GINE_full", "GINE_graph"):
            for seed in training.SEEDS:
                path = RESULTS / "fold_artifacts" / f"fold_{fold}" / f"{name}_s{seed}.pt"
                state = torch.load(path, map_location="cpu", weights_only=True)
                if (state["manifest_sha256"] != digest or state["model_name"] != name or state["seed"] != seed
                        or set(state["train_ids"]) != expected_train or state["outer_fold"] != fold):
                    raise ValueError("Stale or incompatible checkpoint.")
                model, scaler, _ = training.load_checkpoint(path)
                batch = Batch.from_data_list([training.scale_graph(g, scaler, name) for g in graphs])
                with torch.no_grad():
                    per_state = training.forward_batch(model, batch).tolist()
                for entry, estimate in zip(archived, per_state):
                    predictions.append(dict(compound=entry["compound"], state=entry["state"],
                                            model=name, fold=fold, seed=seed, predicted_logk=estimate,
                                            nearest_training_parent=nearest[entry["compound"]][0],
                                            max_parent_tanimoto=nearest[entry["compound"]][1]))
    species = pd.DataFrame(predictions)
    training.write_csv(species, RESULTS / f"{prefix}_species_predictions.csv")
    return species


def score():
    archived = json.loads(ASSET.read_text(encoding="utf-8"))["species"]
    species = score_species(archived, CASES, "external_ph")
    mean_logs = species.groupby(["compound", "model", "state"]).predicted_logk.mean().unstack()
    rows = []
    for (name, model), estimates in mean_logs.iterrows():
        case = CASES[name]
        for ph, observed, error in case["observations"]:
            def mix(pka):
                fraction = 1.0 / (1.0 + 10.0**(pka - ph))
                result = (1.0 - fraction) * 10.0**estimates.neutral + fraction * 10.0**estimates.anion
                return fraction, result
            pka = case["pka"]
            alpha, predicted = mix(pka)
            rows.append(dict(compound=name, parent_id=case["parent"], model=model, pH=ph, pKa=pka,
                             pKa_source=case["pka_source"], anion_fraction=alpha,
                             predicted_neutral_logk=estimates.neutral, predicted_anion_logk=estimates.anion,
                             kapp_pred=predicted, published_kapp=observed, published_plus_minus=error,
                             log10_error=np.log10(predicted/observed),
                             kapp_at_pka_minus_0p5=mix(pka - 0.5)[1], kapp_at_pka_plus_0p5=mix(pka + 0.5)[1],
                             kinetic_source=SOURCE))
    training.write_csv(pd.DataFrame(rows), RESULTS / "external_ph_validation.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-quantum", type=Path, metavar="XTB")
    actions.add_argument("--replay-quantum", type=Path, metavar="XTB")
    args = parser.parse_args()
    if args.prepare_quantum:
        prepare_quantum(args.prepare_quantum.resolve())
    elif args.replay_quantum:
        replay_quantum(args.replay_quantum.resolve())
    else:
        score()


if __name__ == "__main__":
    main()

