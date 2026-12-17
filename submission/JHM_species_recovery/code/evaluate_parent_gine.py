"""Parent-held-out evaluation of the release GINE and fingerprint baselines.

Use the curated release-row manifest described in the revision README.
With no options this script fits five grouped folds and assembles all OOF outputs.
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from recovery_support import recovered_assets, recovery_rows
import numpy as np
import pandas as pd
import rdkit
import sklearn
import torch
import torch_geometric
# Some conda Open Babel builds do not discover their data directory on Windows.
for data_dir in (Path(sys.prefix) / "share/openbabel", Path(sys.prefix) / "Library/share/openbabel"):
    if "BABEL_DATADIR" not in os.environ and (data_dir / "psa.txt").is_file():
        os.environ["BABEL_DATADIR"] = str(data_dir)
from openbabel import openbabel as ob, pybel
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.optim.swa_utils import AveragedModel
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from project_paths import (DATASET2_V3_ASSET_MANIFEST_XLSX, DATASET2_V3_FUKUI_BY_INDEX_PKL,
                           DATASET2_V3_SDF_DIR, FULLDATASET_V4_XLSX, HOMO_DATASET2_V3_BY_INDEX_PKL,
                           REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "models/GINE/ImplicitH_Kekule/Multi"))
from mol_features_GINE_ImplicitH_Kekule_Multi_v4 import (
    NORM_INDICES, TABULAR_FEATURE_NAMES_V23, compute_tabular_features_v23,
    get_atom_features_raw, read_sdf_graph)
from utils.common import make_norm_params, normalize_node_features
from make_parent_splits import endpoint_review

DEFAULT_RESULTS = REPO_ROOT.parent / "results"
SEEDS = (17, 53)
BUDGETS = (80, 160)
SWA = 30
BATCH_SIZE = 64
GNN_MODELS = ("GINE_full", "GINE_no_CC", "GINE_graph")
BASELINES = ("training_mean", "RF_descriptors", "RF_ECFP4")
CC = TABULAR_FEATURE_NAMES_V23.index("n_aliphatic_CC")


def read_manifest(path, split_column="outer_fold"):
    manifest = pd.read_csv(path).sort_values("row_id").reset_index(drop=True)
    source = pd.read_excel(FULLDATASET_V4_XLSX)
    ids = manifest.row_id.to_numpy()
    if not np.issubdtype(ids.dtype, np.integer) or len(set(ids)) != len(ids):
        raise ValueError("Invalid or repeated source row_id")
    if min(ids) < 0 or max(ids) >= len(source):
        raise ValueError("Source row_id out of bounds")
    subset = source.iloc[ids]
    for col in ("compound", "smiles_released"):
        original = {"compound": "Compound", "smiles_released": "SMILES"}[col]
        if list(manifest[col]) != list(subset[original]):
            raise ValueError("Source alignment failed: " + col)
    if not np.allclose(manifest.logk_released, subset.logk, atol=1e-9, rtol=0):
        raise ValueError("Source endpoint alignment failed")
    expected = manifest.logk_released.copy()
    expected.loc[manifest.row_id == 394] = np.log10(490.0)
    reviewed = endpoint_review()
    recovered = recovery_rows()
    expected_smiles = manifest.smiles_released.copy()
    for row in recovered.itertuples():
        hit = manifest.row_id.eq(row.Index)
        if hit.sum() != 1 or manifest.loc[hit,"smiles_released"].iloc[0] != row.original_smiles:
            raise ValueError("Missing or mismatched recovery row")
        expected.loc[hit] = np.log10(row.source_k)
        expected_smiles.loc[hit] = row.corrected_smiles
    if not expected_smiles.equals(manifest.smiles):
        raise ValueError("Undocumented structure change")
    if (set(reviewed.index[reviewed.decision.eq("exclude")]) - set(recovered.index)).intersection(ids):
        raise ValueError("Excluded source endpoints are present in the manifest")
    for row in reviewed[reviewed.decision.eq("correct")].itertuples():
        if row.Index not in ids:
            raise ValueError("Missing source-corrected endpoint")
        expected.loc[manifest.row_id == row.Index] = np.log10(float(row.corrected_k))
    if not np.allclose(manifest.logk, expected, atol=1e-9, rtol=0):
        raise ValueError("Curated labels disagree with the source-verified correction ledger")
    if split_column != "outer_fold":
        raise ValueError("The supplied release uses the locked parent assignment in outer_fold.")
    if manifest.parent_id.isna().any() or manifest.groupby("parent_id").outer_fold.nunique().max() != 1:
        raise ValueError("Missing or overlapping parent groups")
    if set(manifest.outer_fold) != set(range(5)):
        raise ValueError("Expected five labeled outer folds")
    return manifest


def load_raw_graphs(frame):
    """Return {source row_id: unscaled PyG Data}, with SDF atom ordering."""
    if not np.isclose(pybel.readstring("smi", "CCO").calcdesc(["TPSA"])["TPSA"], 20.23, atol=0.05):
        raise RuntimeError("Open Babel TPSA tables unavailable; set BABEL_DATADIR to the folder containing psa.txt")
    assets = pd.read_excel(DATASET2_V3_ASSET_MANIFEST_XLSX).set_index("SMILES", verify_integrity=True)
    with open(DATASET2_V3_FUKUI_BY_INDEX_PKL, "rb") as fh:
        fukui = pickle.load(fh)
    with open(HOMO_DATASET2_V3_BY_INDEX_PKL, "rb") as fh:
        homo = pickle.load(fh)
    sdfs = {}
    for path in DATASET2_V3_SDF_DIR.glob("*.sdf"):
        idx = int(path.stem.rsplit("_", 1)[1])
        if idx in sdfs:
            raise ValueError(f"Duplicate SDF identifier {idx}")
        sdfs[idx] = path
    assets = recovered_assets(assets, sdfs, homo, fukui)
    graphs = {}
    with tempfile.TemporaryDirectory() as tmp:
        # The Windows Open Babel reader requires filenames it can encode.
        path = Path(tmp) / "structure.sdf"
        for row in frame.itertuples():
            asset_id = int(assets.loc[row.smiles, "DatasetIdx"])
            shutil.copyfile(sdfs[asset_id], path)
            sdf_mol = Chem.MolFromMolBlock(path.read_bytes().decode("latin-1"), removeHs=True)
            smi_mol = Chem.MolFromSmiles(row.smiles)
            if sdf_mol is None or smi_mol is None or Chem.MolToSmiles(sdf_mol) != Chem.MolToSmiles(smi_mol):
                raise ValueError(f"SMILES/SDF identity or stereo mismatch at row {row.row_id}")
            atomic_numbers, edges, edge_attr, obmol = read_sdf_graph(str(path))
            numbers = [atom.GetAtomicNum() for atom in sdf_mol.GetAtoms()]
            if numbers != atomic_numbers or len(numbers) != len(fukui[asset_id]):
                raise ValueError(f"Incompatible atom order or Fukui count at row {row.row_id}")
            node = get_atom_features_raw(numbers, obmol, fukui[asset_id], str(path))
            tab = compute_tabular_features_v23(row.smiles, homo[asset_id], fukui[asset_id])
            if node.shape != (len(numbers), 19) or len(tab) != 9 or not np.isfinite(node).all() or not np.isfinite(tab).all():
                raise ValueError(f"Invalid features at row {row.row_id}")
            graphs[row.row_id] = Data(
                x=torch.as_tensor(node, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                edge_attr=torch.tensor(edge_attr, dtype=torch.float32).reshape(-1, 4),
                tabular=torch.tensor(tab, dtype=torch.float32).reshape(1, 9),
                y=torch.tensor([row.logk], dtype=torch.float32))
    return graphs


def fit_scaler(raw, ids):
    nodes = [raw[i].x.numpy() for i in ids]
    node_minmax = make_norm_params(range(len(nodes)), nodes, NORM_INDICES)
    tab = np.concatenate([raw[i].tabular.numpy() for i in ids])
    return {"node_minmax": node_minmax, "tab_min": tab.min(axis=0).tolist(), "tab_max": tab.max(axis=0).tolist()}


def scale_graph(graph, scaler, model_name):
    tab_min = np.array(scaler["tab_min"], dtype=np.float32)
    delta = np.array(scaler["tab_max"], dtype=np.float32) - tab_min
    delta[delta == 0] = 1.0
    tab = (graph.tabular.numpy() - tab_min) / delta
    if model_name == "GINE_no_CC":
        tab[:, CC] = 0
    if model_name == "GINE_graph":
        tab = tab[:, :0]
    node = normalize_node_features(graph.x.numpy(), scaler["node_minmax"])
    return Data(x=torch.from_numpy(node), edge_index=graph.edge_index,
                edge_attr=graph.edge_attr, tabular=torch.from_numpy(tab.copy()), y=graph.y)


class ParentGINE(nn.Module):
    """Release EdgeGIN_v417, fixed widths; graph-only uses a zero-width tabular input."""
    def __init__(self, model_name):
        super().__init__()
        tab_dim = 0 if model_name == "GINE_graph" else 9
        self.node_encoder = nn.Linear(19, 64)
        def make_conv():
            mlp = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0), nn.Linear(64, 64))
            return GINEConv(mlp, eps=0.0, train_eps=True, edge_dim=4)
        self.conv1 = make_conv()
        self.bridge = nn.Linear(64, 64)
        self.conv2 = make_conv()
        self.dropout = nn.Dropout(0.15)
        self.fc1 = nn.Linear(128 + tab_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x, edge_index, edge_attr, batch, tabular):
        x = self.dropout(self.conv1(self.node_encoder(x), edge_index, edge_attr).relu())
        x = self.conv2(self.bridge(x), edge_index, edge_attr).relu()
        pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), tabular], dim=1)
        return self.fc_out(self.fc2(self.dropout(self.fc1(pooled).relu())).relu()).flatten()


def forward_batch(model, batch):
    return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.tabular)


def load_checkpoint(path):
    """Return (CPU eval model, scaler, variant name). Apply scale_graph to raw test entries."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    name = state["model_name"]
    model = ParentGINE(name)
    model.load_state_dict(state["weights"])
    return model.eval(), state["scaler"], name


def rmse(actual, pred):
    return float(np.sqrt(np.mean(np.square(np.array(actual, float) - np.array(pred, float)))))


def run_fit(raw, train, evaluate, variant, seed, budget, selecting):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaler = fit_scaler(raw, train)
    tr = {i: scale_graph(raw[i], scaler, variant) for i in train}
    ev = Batch.from_data_list([scale_graph(raw[i], scaler, variant) for i in evaluate])
    model = ParentGINE(variant)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    snapshots = {}
    validation = {}
    targets = BUDGETS if selecting else (budget,)
    for epoch in range(1, budget + 1):
        model.train()
        shuffle = rng.permutation(train)
        for start in range(0, len(train), BATCH_SIZE):
            batch = Batch.from_data_list([tr[i] for i in shuffle[start:start + BATCH_SIZE]])
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(forward_batch(model, batch), batch.y)
            loss.backward()
            opt.step()
        for n in targets:
            if epoch == n - SWA + 1:
                snapshots[n] = AveragedModel(model)
            if n - SWA < epoch <= n:
                snapshots[n].update_parameters(model)
            if selecting and epoch == n:
                snapshots[n].eval()
                with torch.no_grad():
                    validation[n] = rmse(ev.y.numpy(), forward_batch(snapshots[n], ev).numpy())
    if selecting:
        return validation
    out = snapshots[budget].module.eval()
    with torch.no_grad():
        prediction = forward_batch(out, ev).numpy().copy()
    return prediction, {"weights": out.state_dict(), "scaler": scaler, "model_name": variant,
                        "seed": seed, "epochs": budget, "train_ids": list(map(int, train)),
                        "test_ids": list(map(int, evaluate))}


def write_csv(frame, path):
    temp = path.with_name(path.name + ".partial")
    frame.to_csv(temp, index=False, encoding="utf-8")
    os.replace(temp, path)


def run_fold(job):
    fold, manifest_path, out, threads, split_column = job
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    data = read_manifest(manifest_path, split_column)
    raw = load_raw_graphs(data)
    train = data.loc[data.outer_fold != fold]
    test = data.loc[data.outer_fold == fold]
    train_ids, test_ids = train.row_id.to_numpy(), test.row_id.to_numpy()
    inner_group = "parent_id"
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=912 + fold)
    inner_train, inner_val = next(split.split(train_ids, groups=train[inner_group]))
    inner = train.iloc[inner_train]
    val = train.iloc[inner_val]
    if set(inner[inner_group]) & set(val[inner_group]) or set(inner.parent_id) & set(val.parent_id) or set(train.parent_id) & set(test.parent_id):
        raise ValueError("Parent group leakage")
    folder = out / "fold_artifacts" / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    choices = {}
    tuning = []
    for variant in ("GINE_full", "GINE_graph"):
        scores = run_fit(raw, inner.row_id.to_numpy(), val.row_id.to_numpy(), variant, SEEDS[0], max(BUDGETS), True)
        choices[variant] = min(BUDGETS, key=lambda n: (scores[n], n))
        for n, score in scores.items():
            tuning.append({"model": variant, "outer_fold": fold, "epochs": n, "inner_rmse": score,
                           "selected": n == choices[variant]})
    choices["GINE_no_CC"] = choices["GINE_full"]
    write_csv(pd.DataFrame(tuning), folder / "epoch_selection.csv")
    write_csv(train.assign(inner_role=np.where(train.row_id.isin(val.row_id), "validation", "train"))[
        ["outer_fold", "row_id", "parent_id", "inner_role"]].rename(columns={"outer_fold": "source_outer_fold"}),
        folder / "inner_split.csv")
    predictions = []
    for variant in GNN_MODELS:
        pred = []
        for seed in SEEDS:
            p, state = run_fit(raw, train_ids, test_ids, variant, seed, choices[variant], False)
            state["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            state["split_column"] = split_column
            state["outer_fold"] = int(fold)
            path = folder / f"{variant}_s{seed}.pt"
            torch.save(state, path.with_suffix(".partial"))
            os.replace(path.with_suffix(".partial"), path)
            pred.append(p)
        result = test.assign(model=variant, predicted_s17=pred[0], predicted_s53=pred[1],
                             predicted=(np.asarray(pred, dtype=np.float64).mean(axis=0)))
        predictions.append(result)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ecfp = {row.row_id: fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(row.smiles)) for row in data.itertuples()}
    desc = {i: graph.tabular.numpy().ravel() for i, graph in raw.items()}
    for variant in BASELINES:
        if variant == "training_mean":
            p = np.repeat(train.logk.mean(), len(test))
        else:
            x = desc if variant == "RF_descriptors" else ecfp
            forest = RandomForestRegressor(n_estimators=500, max_features=1.0, min_samples_leaf=1,
                                           n_jobs=2, random_state=17)
            forest.fit(np.stack([x[i] for i in train_ids]), train.logk)
            p = forest.predict(np.stack([x[i] for i in test_ids]))
        predictions.append(test.assign(model=variant, predicted=p))
    cols = ["row_id","compound","smiles","parent_id","outer_fold","logk","model","predicted","predicted_s17","predicted_s53"]
    write_csv(pd.concat(predictions, ignore_index=True)[cols], folder / "predictions.csv")
    print(f"Completed outer fold {fold}; selected epochs {choices}", flush=True)


def metrics(frame):
    y, p = frame.logk.to_numpy(), frame.predicted.to_numpy()
    return {"rows": len(y), "parents": frame.parent_id.nunique(), "R2": r2_score(y, p),
            "RMSE": rmse(y, p), "MAE": mean_absolute_error(y, p)}


def assemble(manifest_path, out, split_column="outer_fold"):
    manifest = read_manifest(manifest_path, split_column)
    source = out / "fold_artifacts"
    folds = sorted(set(manifest.outer_fold))
    pred = pd.concat([pd.read_csv(source / f"fold_{fold}/predictions.csv") for fold in folds], ignore_index=True)
    if pred.duplicated(["model","row_id"]).any() or set(pred.model) != set(GNN_MODELS + BASELINES):
        raise ValueError("Incomplete or duplicated model predictions")
    for name, block in pred.groupby("model"):
        actual = block.sort_values("row_id")
        if list(actual.row_id) != list(manifest.row_id) or list(actual.outer_fold) != list(manifest.outer_fold):
            raise ValueError("OOF coverage or fold mismatch for " + name)
        if not np.isfinite(actual.predicted).all() or not np.allclose(actual.logk, manifest.logk):
            raise ValueError("Non-finite or misaligned predictions")
    write_csv(pred.sort_values(["model","row_id"]), out / "oof_predictions.csv")
    pooled = [{"model": name, **metrics(frame)} for name, frame in pred.groupby("model",sort=False)]
    by_fold = [{"model": name, "outer_fold": fold, **metrics(frame)}
               for (name,fold), frame in pred.groupby(["model","outer_fold"])]
    write_csv(pd.DataFrame(pooled), out / "metrics.csv")
    write_csv(pd.DataFrame(by_fold), out / "fold_metrics.csv")
    write_csv(pd.concat([pd.read_csv(source / f"fold_{fold}/epoch_selection.csv") for fold in folds]),out / "epoch_selection.csv")
    print(pd.DataFrame(pooled).to_string(index=False))


def verify_run(manifest_path, out, split_column):
    """Replay every held-out GNN prediction directly from saved fold weights."""
    torch.set_num_threads(1)
    manifest = read_manifest(manifest_path, split_column)
    raw = load_raw_graphs(manifest)
    expected_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    saved = pd.read_csv(out / "oof_predictions.csv")
    report = []
    for fold in sorted(set(manifest.outer_fold)):
        test = manifest.loc[manifest.outer_fold.eq(fold)]
        fit = manifest.loc[manifest.outer_fold.ne(fold)]
        for variant in GNN_MODELS:
            rows = saved.loc[saved.outer_fold.eq(fold) & saved.model.eq(variant)].set_index("row_id").loc[test.row_id]
            replays = []
            for seed in SEEDS:
                ckpt = out / f"fold_artifacts/fold_{fold}/{variant}_s{seed}.pt"
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                if (state["manifest_sha256"] != expected_hash or state["split_column"] != split_column
                        or state["outer_fold"] != fold or state["seed"] != seed or state["model_name"] != variant
                        or set(state["train_ids"]) != set(fit.row_id) or state["test_ids"] != list(test.row_id)):
                    raise ValueError("Mismatched fold/manifest: " + str(ckpt))
                model, scaler, _ = load_checkpoint(ckpt)
                graphs = Batch.from_data_list([scale_graph(raw[i], scaler, variant) for i in test.row_id])
                with torch.no_grad():
                    pred = forward_batch(model, graphs).numpy()
                difference = np.max(np.abs(pred - rows[f"predicted_s{seed}"].to_numpy()))
                if difference > 2e-5:
                    raise ValueError(f"Held-out replay mismatch: {ckpt}, {difference}")
                replays.append(pred)
                report.append({"outer_fold": fold, "model": variant, "seed": seed, "rows": len(rows),
                               "max_abs_difference": difference})
            if not np.allclose(np.mean(replays, axis=0, dtype=float), rows.predicted, atol=2e-5, rtol=0):
                raise ValueError("Seed-mean mismatch")
    write_csv(pd.DataFrame(report), out / "checkpoint_replay.csv")
    print(f"Verified {len(report)} checkpoints; largest absolute prediction deviation "
          f"{max(r['max_abs_difference'] for r in report):.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_RESULTS / "split_manifest.csv")
    ap.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--split-column", choices=["outer_fold"], default="outer_fold")
    ap.add_argument("--verify-only", action="store_true", help="Replay stored held-out predictions without refitting")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads per worker")
    args = ap.parse_args()
    manifest = read_manifest(args.manifest, args.split_column)
    if args.verify_only:
        verify_run(args.manifest, args.output, args.split_column)
        return
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [(k, args.manifest, args.output, args.threads, args.split_column) for k in sorted(set(manifest.outer_fold))]
    if args.jobs == 1:
        for job in jobs:
            run_fold(job)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run_fold, jobs))
    assemble(args.manifest, args.output, args.split_column)
    environment = {"python": platform.python_version(), "torch": torch.__version__, "device": "cpu",
                   "pyg": torch_geometric.__version__, "rdkit": rdkit.__version__, "openbabel": ob.OBReleaseVersion(),
                   "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                   "threads": args.threads, "seeds": SEEDS, "split_column": args.split_column,
                   "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    (args.output / "fit_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

