"""Shared runner for KANO benchmark v4 variants.

v4 changes from v2_3 baseline:
  - Dataset: FullDataset_ready_v4.xlsx (updated compound set)
  - Results dir / combo name include _v4 suffix to avoid collision with v2_3 runs

KANO normally builds graphs from SMILES. For the SDF benchmark variants we pass
SDF paths through the `smiles` CSV column and enable SDF parsing in
chemprop.features.featurization via environment variables.
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import glob
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

ROOT_DIR = REPO_ROOT
KANO_DIR = ROOT_DIR.parent
if str(KANO_DIR) not in sys.path:
    sys.path.insert(0, str(KANO_DIR))

from project_paths import (  # noqa: E402
    DATASET2_FUKUI_BY_INDEX_PKL,
    DATASET2_V3_SDF_EXPLICITH_DIR,
    DATASET2_V3_ASSET_MANIFEST_XLSX,
    DATASET2_V3_SDF_DIR,
    FULLDATASET_V4_XLSX,
    HOMO_DATASET2_BY_INDEX_PKL,
)
from utils.mol_features import TABULAR_FEATURE_NAMES_V23, compute_tabular_features_v23  # noqa: E402

N_REPEATS = 6
N_SPLITS = 5
TOTAL_FOLDS = N_REPEATS * N_SPLITS
INNER_SPLITS = 5
EPOCHS = 100
USE_SWA = True
MIN_SWA_EPOCHS = 5
SWA_FRACTION = 0.3
EXPECTED_ROWS = 432

CHECKPOINT = KANO_DIR / "dumped" / "pretrained_graph_encoder" / "original_CMPN_0623_1350_14000th_epoch.pkl"


def safe_name(name):
    return (
        str(name)
        .replace(" ", "_").replace("/", "_").replace("\\", "_")
        .replace("*", "").replace("(", "_").replace(")", "_")
        .replace(",", "_").replace("'", "_")
    )


def safe_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.allclose(np.var(y_true), 0.0):
        return np.nan
    return float(r2_score(y_true, y_pred))


def safe_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float))))


def safe_pearson_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.allclose(np.std(y_true), 0.0) or np.allclose(np.std(y_pred), 0.0):
        return np.nan
    try:
        return float(pearsonr(y_true, y_pred)[0] ** 2)
    except Exception:
        return np.nan


def metric_row(name, y_true, y_pred):
    return {
        "Ensemble": name,
        "R2": safe_r2(y_true, y_pred),
        "RMSE": safe_rmse(y_true, y_pred),
        "Pearson_R2": safe_pearson_r2(y_true, y_pred),
    }


def normalized_weights(raw_weights):
    w = np.asarray(raw_weights, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, 0.0, None)
    if np.allclose(w.sum(), 0.0):
        w = np.ones_like(w, dtype=float)
    return w / w.sum()


def values_to_percentiles(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return np.array([0.5], dtype=float)
    ranks = rankdata(values, method="average")
    return (ranks - 1.0) / (len(values) - 1.0)


def weighted_rank_ensemble(pred_matrix, weights, reference_values):
    percentiles = np.vstack([values_to_percentiles(row) for row in pred_matrix])
    avg_percentile = np.average(percentiles, axis=0, weights=weights)
    return np.quantile(np.asarray(reference_values, dtype=float), np.clip(avg_percentile, 0.0, 1.0))


class KanoBenchmarkRunnerV4:
    def __init__(self, hydrogen_mode, aromatic_mode, modal, script_dir):
        if hydrogen_mode not in {"ImplicitH", "ExplicitH"}:
            raise ValueError(f"Unknown hydrogen_mode={hydrogen_mode}")
        if aromatic_mode not in {"Kekule", "delocalized"}:
            raise ValueError(f"Unknown aromatic_mode={aromatic_mode}")
        if modal not in {"Single", "Multi"}:
            raise ValueError(f"Unknown modal={modal}")

        self.hydrogen_mode = hydrogen_mode
        self.aromatic_mode = aromatic_mode
        self.modal = modal
        self.base_dir = Path(script_dir).resolve()
        self.combo_name = f"KANO_{hydrogen_mode}_{aromatic_mode}_{modal}_v4"
        self.exp_name = f"kO3_{self.combo_name}"
        self.use_tabular = modal == "Multi"

        os.environ["KANO_INPUT_IS_SDF"] = "1"
        os.environ["KANO_BOND_DROP_RING"] = "1"
        os.environ["KANO_SDF_AROMATIC_MODE"] = "delocalized" if aromatic_mode == "delocalized" else "kekule"

        self.sdf_dir = Path(DATASET2_V3_SDF_EXPLICITH_DIR if hydrogen_mode == "ExplicitH" else DATASET2_V3_SDF_DIR)
        self.data_prep_dir = RESULTS_ROOT / f"data_{self.combo_name}"
        self.splits_dir = self.data_prep_dir / "splits"
        self.feat_dir = self.data_prep_dir / "tabular_features"
        self.full_dataset_csv = self.data_prep_dir / f"{self.combo_name}_fulldataset_v4.csv"
        self.full_dataset_meta_path = self.data_prep_dir / f"{self.combo_name}_meta.xlsx"
        self.split_index_path = self.data_prep_dir / f"{self.combo_name}_split_index.xlsx"
        self.tab_raw_cache = self.feat_dir / "tabular_features_raw.npy"
        self.dataset_idx_cache = self.feat_dir / "dataset_indices.npy"

        self.results_dir = RESULTS_ROOT / f"results_{self.combo_name}"
        self.summary_path = self.results_dir / f"{self.combo_name}_Results_Summary.xlsx"
        self.pred_path = self.results_dir / f"{self.combo_name}_Results_Prediction.xlsx"
        self.registry_path = self.results_dir / "Fold_Model_Registry.xlsx"
        self.ensemble_path = self.results_dir / "CrossValidation_Ensemble_Predictions.xlsx"
        self.ensemble_summary_path = self.results_dir / "CrossValidation_Ensemble_Summary.xlsx"

        for path in [self.data_prep_dir, self.splits_dir, self.results_dir]:
            path.mkdir(parents=True, exist_ok=True)
        if self.use_tabular:
            self.feat_dir.mkdir(parents=True, exist_ok=True)

    def resolve_sdf_path(self, compound_name, dataset_idx):
        candidates = [str(compound_name).strip()]
        base_name = re.sub(
            r"\s*\((anion|cation|protonated|deprotonated|monoanion|dianion)\)\s*$",
            "",
            candidates[0],
            flags=re.IGNORECASE,
        )
        if base_name != candidates[0]:
            candidates.append(base_name)
        for name in candidates:
            sdf_path = self.sdf_dir / f"{safe_name(name)}_{dataset_idx}.sdf"
            if sdf_path.exists():
                return sdf_path
        return self.sdf_dir / f"{safe_name(candidates[0])}_{dataset_idx}.sdf"

    def prepare_full_dataset(self):
        df = pd.read_excel(str(FULLDATASET_V4_XLSX), sheet_name="Sheet1")
        required_cols = {"Compound", "logk", "SMILES"}
        missing = required_cols.difference(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {FULLDATASET_V4_XLSX}: {sorted(missing)}")

        df = df[["Compound", "logk", "SMILES"]].dropna(subset=["logk", "SMILES"]).reset_index(drop=True)
        manifest = pd.read_excel(str(DATASET2_V3_ASSET_MANIFEST_XLSX))
        smiles_to_dataset_idx = manifest.set_index("SMILES")["DatasetIdx"].to_dict()
        df["DatasetIdx"] = df["SMILES"].map(smiles_to_dataset_idx)
        if df["DatasetIdx"].isna().any():
            missing_rows = df[df["DatasetIdx"].isna()]["Compound"].tolist()[:10]
            raise ValueError(f"DatasetIdx missing for {df['DatasetIdx'].isna().sum()} rows, examples={missing_rows}")
        df["DatasetIdx"] = df["DatasetIdx"].astype(int)
        df["SDFPath"] = [str(self.resolve_sdf_path(row.Compound, row.DatasetIdx)) for row in df.itertuples()]
        df = df[df["SDFPath"].map(os.path.exists)].reset_index(drop=True)
        df["SampleIdx"] = np.arange(len(df))

        if len(df) != EXPECTED_ROWS:
            print(f"  [INFO] Expected {EXPECTED_ROWS} rows; found {len(df)} usable rows.")

        df[["SDFPath", "logk"]].rename(columns={"SDFPath": "smiles"}).to_csv(self.full_dataset_csv, index=False)
        df.to_excel(self.full_dataset_meta_path, index=False)
        return df

    def write_split_csv(self, df, indices, path):
        df.loc[indices, ["SDFPath", "logk"]].rename(columns={"SDFPath": "smiles"}).to_csv(path, index=False)

    def ensure_cv_splits(self, df):
        split_rows = []
        idx_all = np.arange(len(df))
        for repeat in range(N_REPEATS):
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
            for fold_idx, (train_idx, test_idx) in enumerate(kf.split(idx_all)):
                fold_id = repeat * N_SPLITS + fold_idx
                train_path = self.splits_dir / f"{self.combo_name}_R{repeat}_F{fold_idx}_train.csv"
                test_path = self.splits_dir / f"{self.combo_name}_R{repeat}_F{fold_idx}_test.csv"
                self.write_split_csv(df, train_idx, train_path)
                self.write_split_csv(df, test_idx, test_path)
                split_rows.append({
                    "Repeat": repeat,
                    "Fold": fold_idx,
                    "FoldID": fold_id,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "TrainPath": str(train_path),
                    "TestPath": str(test_path),
                    "TrainIndices": ",".join(map(str, train_idx.tolist())),
                    "TestIndices": ",".join(map(str, test_idx.tolist())),
                })
        pd.DataFrame(split_rows).to_excel(self.split_index_path, index=False)

    def split_indices_for_fold(self, num_samples, repeat, fold_idx):
        idx_all = np.arange(num_samples)
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
        for current_fold, (train_idx, test_idx) in enumerate(kf.split(idx_all)):
            if current_fold == fold_idx:
                return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)
        raise ValueError(f"Fold not found: repeat={repeat}, fold={fold_idx}")

    def compute_or_load_tabular_raw(self, df):
        if not self.use_tabular:
            return None
        if self.tab_raw_cache.exists() and self.dataset_idx_cache.exists():
            tab_all = np.load(self.tab_raw_cache)
            dataset_indices = np.load(self.dataset_idx_cache)
            if len(tab_all) == len(df) and tab_all.ndim == 2 and tab_all.shape[1] == len(TABULAR_FEATURE_NAMES_V23):
                print(f"Loaded cached tabular features: {tab_all.shape}")
                return tab_all.astype(np.float32)

        with open(str(HOMO_DATASET2_BY_INDEX_PKL), "rb") as f:
            homo_by_index = pickle.load(f)
        with open(str(DATASET2_FUKUI_BY_INDEX_PKL), "rb") as f:
            fukui_by_index = pickle.load(f)

        rows = []
        for row in df.itertuples():
            homo_ev = float(homo_by_index.get(int(row.DatasetIdx), 0.0))
            fukui_arr = np.asarray(fukui_by_index.get(int(row.DatasetIdx), np.zeros(0)), dtype=np.float32)
            rows.append(compute_tabular_features_v23(row.SMILES, homo_ev, fukui_arr))

        tab_all = np.asarray(rows, dtype=np.float32)
        np.save(self.tab_raw_cache, tab_all)
        np.save(self.dataset_idx_cache, df["DatasetIdx"].to_numpy(dtype=int))
        print(f"Computed tabular features: {tab_all.shape}")
        return tab_all

    def save_scaled_features(self, tab_all, fit_indices, eval_indices, path):
        scaler = MinMaxScaler()
        scaler.fit(tab_all[np.asarray(fit_indices, dtype=int)])
        features = scaler.transform(tab_all[np.asarray(eval_indices, dtype=int)]).astype(np.float32)
        np.savez_compressed(path, features=features)

    def feature_path_for(self, prefix, repeat, fold_idx, kind):
        return self.feat_dir / f"{prefix}_R{repeat}_F{fold_idx}_{kind}.npz"

    def compute_swa_last_epochs(self, final_epoch):
        return max(MIN_SWA_EPOCHS, int(round(final_epoch * SWA_FRACTION)))

    def run_kano_train(
        self,
        train_path,
        test_path,
        repeat,
        exp_id,
        epochs,
        train_feat_path=None,
        test_feat_path=None,
        select_by_test=False,
        use_swa=False,
        swa_last_epochs=None,
    ):
        cmd = [
            sys.executable,
            str(KANO_DIR / "train.py"),
            "--data_path", str(train_path),
            "--separate_test_path", str(test_path),
            "--dataset_type", "regression",
            "--metric", "rmse",
            "--epochs", str(epochs),
            "--num_runs", "1",
            "--batch_size", "50",
            "--seed", str(repeat),
            "--init_lr", "1e-4",
            "--split_type", "random",
            "--step", "functional_prompt",
            "--exp_name", self.exp_name,
            "--exp_id", exp_id,
            "--checkpoint_path", str(CHECKPOINT),
            "--no_validation",
        ]
        if self.use_tabular:
            cmd.extend([
                "--features_path", str(train_feat_path),
                "--separate_test_features_path", str(test_feat_path),
            ])
        if select_by_test:
            cmd.append("--select_by_test")
        if use_swa:
            if swa_last_epochs is None:
                raise ValueError("swa_last_epochs must be provided when use_swa=True.")
            cmd.extend(["--use_swa", "--swa_last_epochs", str(swa_last_epochs)])
        env = os.environ.copy()
        env["KANO_INPUT_IS_SDF"] = "1"
        env["KANO_BOND_DROP_RING"] = "1"
        env["KANO_SDF_AROMATIC_MODE"] = "delocalized" if self.aromatic_mode == "delocalized" else "kekule"
        return subprocess.run(cmd, cwd=str(KANO_DIR), text=True, capture_output=True, env=env)

    def parse_best_epoch(self, train_stdout):
        matches = re.findall(r"best (?:validation|test) rmse = [\d.]+ on epoch (\d+)", train_stdout)
        return int(matches[-1]) if matches else None

    def find_train_log(self, exp_id):
        pattern = KANO_DIR / "dumped" / f"*{self.exp_name}" / exp_id / "train.log"
        matches = glob.glob(str(pattern))
        return max(matches, key=os.path.getmtime) if matches else None

    def parse_best_epoch_from_artifacts(self, exp_id, train_stdout):
        best_epoch = self.parse_best_epoch(train_stdout)
        if best_epoch is not None:
            return best_epoch
        log_path = self.find_train_log(exp_id)
        if log_path is not None:
            with open(log_path) as f:
                best_epoch = self.parse_best_epoch(f.read())
            if best_epoch is not None:
                return best_epoch
        raise RuntimeError(f"Could not parse best epoch for {exp_id}; refusing to fall back to EPOCHS={EPOCHS}.")

    def nested_cv_final_epoch(self, df, tab_all, outer_train_idx, repeat, fold_idx, fold_id):
        inner_epochs = []
        inner_dir = self.splits_dir / "inner" / f"R{repeat}_F{fold_idx}"
        inner_dir.mkdir(parents=True, exist_ok=True)
        inner_kf = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=fold_id)
        outer_train_idx = np.asarray(outer_train_idx, dtype=int)

        for inner_num, (inner_tr_local, inner_test_local) in enumerate(inner_kf.split(outer_train_idx)):
            inner_train_idx = outer_train_idx[inner_tr_local]
            inner_test_idx = outer_train_idx[inner_test_local]
            inner_train_path = inner_dir / f"inner{inner_num}_train.csv"
            inner_test_path = inner_dir / f"inner{inner_num}_test.csv"
            self.write_split_csv(df, inner_train_idx, inner_train_path)
            self.write_split_csv(df, inner_test_idx, inner_test_path)

            inner_train_feat_path = inner_test_feat_path = None
            if self.use_tabular:
                inner_train_feat_path = inner_dir / f"inner{inner_num}_train_features.npz"
                inner_test_feat_path = inner_dir / f"inner{inner_num}_test_features.npz"
                self.save_scaled_features(tab_all, inner_train_idx, inner_train_idx, inner_train_feat_path)
                self.save_scaled_features(tab_all, inner_train_idx, inner_test_idx, inner_test_feat_path)

            inner_exp_id = f"R{repeat}_F{fold_idx}_inner{inner_num}"
            result = self.run_kano_train(
                inner_train_path,
                inner_test_path,
                repeat=fold_id + inner_num,
                exp_id=inner_exp_id,
                epochs=EPOCHS,
                train_feat_path=inner_train_feat_path,
                test_feat_path=inner_test_feat_path,
                select_by_test=True,
            )
            if result.returncode != 0:
                print(f"  [ERROR] inner CV train.py failed for {inner_exp_id}:")
                print(result.stderr[-3000:])
                continue

            best_epoch = self.parse_best_epoch_from_artifacts(inner_exp_id, result.stdout)
            inner_epochs.append(int(best_epoch))
            print(f"  [Inner {inner_num}] best_epoch={best_epoch}")

        if not inner_epochs:
            raise RuntimeError(f"No inner epochs collected for R{repeat}_F{fold_idx}; aborting instead of using EPOCHS.")
        return max(1, int(np.median(inner_epochs))), inner_epochs

    def find_model_pt(self, exp_id):
        pattern = KANO_DIR / "dumped" / f"*{self.exp_name}" / exp_id / "run_0" / "model_0" / "model.pt"
        matches = glob.glob(str(pattern))
        return max(matches, key=os.path.getmtime) if matches else None

    def get_predictions(self, model_pt_path, data_csv_path, feat_npz_path=None):
        import torch
        from chemprop.data.utils import get_data
        from chemprop.train.predict import predict
        from chemprop.utils import load_args, load_checkpoint, load_scalers

        ckpt_args = load_args(model_pt_path)
        ckpt_args.cuda = torch.cuda.is_available()
        ckpt_args.no_cache = True
        if self.use_tabular:
            ckpt_args.features_path = [str(feat_npz_path)]

        scaler, features_scaler = load_scalers(model_pt_path)
        model = load_checkpoint(model_pt_path, cuda=ckpt_args.cuda)
        features_arg = [str(feat_npz_path)] if self.use_tabular else None
        data = get_data(path=str(data_csv_path), args=ckpt_args, features_path=features_arg)
        if features_scaler is not None:
            data.normalize_features(features_scaler)
        preds = predict(model=model, prompt=False, data=data, batch_size=ckpt_args.batch_size, scaler=scaler)
        return [p[0] for p in preds], [t[0] for t in data.targets()]

    def run(self):
        os.chdir(str(KANO_DIR))  # featurization.py loads 'initial/ele2emb.pkl' via relative path
        print(f"Running {self.combo_name}")
        print(f"SDF dir: {self.sdf_dir}")
        print("KANO bond feature: IsInRing dropped; aromatic mode:", self.aromatic_mode)

        df_full = self.prepare_full_dataset()
        self.ensure_cv_splits(df_full)
        tab_all = self.compute_or_load_tabular_raw(df_full)
        target_y = df_full["logk"].to_numpy(dtype=float)
        num_samples = len(df_full)
        print(f"Prepared dataset: {num_samples} rows")

        if self.summary_path.exists() and self.pred_path.exists():
            summary_list = pd.read_excel(self.summary_path).to_dict("records")
            pred_frames = [pd.read_excel(self.pred_path)]
            done_folds = {(int(r["Repeat"]), int(r["Fold"])) for r in summary_list}
            print(f"Resuming - {len(done_folds)}/{TOTAL_FOLDS} folds already done\n")
        else:
            summary_list, pred_frames, done_folds = [], [], set()

        registry_records = []
        if self.registry_path.exists():
            registry_records = pd.read_excel(self.registry_path).to_dict("records")
        registry_index = {(int(r["Repeat"]), int(r["Fold"])): r for r in registry_records}

        total_start = time.time()
        for repeat in range(N_REPEATS):
            for fold_idx in range(N_SPLITS):
                if (repeat, fold_idx) in done_folds:
                    print(f"[SKIP] Repeat {repeat}  Fold {fold_idx} - already done")
                    continue

                fold_id = repeat * N_SPLITS + fold_idx
                exp_id = f"R{repeat}_F{fold_idx}"
                train_idx, test_idx = self.split_indices_for_fold(num_samples, repeat, fold_idx)
                train_path = self.splits_dir / f"{self.combo_name}_R{repeat}_F{fold_idx}_train.csv"
                test_path = self.splits_dir / f"{self.combo_name}_R{repeat}_F{fold_idx}_test.csv"
                train_feat_path = test_feat_path = full_feat_path = None
                if self.use_tabular:
                    train_feat_path = self.feature_path_for("outer", repeat, fold_idx, "train")
                    test_feat_path = self.feature_path_for("outer", repeat, fold_idx, "test")
                    full_feat_path = self.feature_path_for("outer", repeat, fold_idx, "full")

                print(f"\n{'=' * 65}")
                print(f"Fold {fold_id + 1:2d}/30  |  Repeat {repeat}  Fold {fold_idx}")
                print(f"{'=' * 65}")
                t0 = time.time()

                final_epoch, inner_epochs = self.nested_cv_final_epoch(df_full, tab_all, train_idx, repeat, fold_idx, fold_id)
                print(f"  Nested-CV final_epoch={final_epoch}  inner_epochs={inner_epochs}")

                if self.use_tabular:
                    self.save_scaled_features(tab_all, train_idx, train_idx, train_feat_path)
                    self.save_scaled_features(tab_all, train_idx, test_idx, test_feat_path)
                    self.save_scaled_features(tab_all, train_idx, np.arange(num_samples), full_feat_path)

                swa_last_epochs = self.compute_swa_last_epochs(final_epoch) if USE_SWA else None
                result = self.run_kano_train(
                    train_path=train_path,
                    test_path=test_path,
                    repeat=repeat,
                    exp_id=exp_id,
                    epochs=final_epoch,
                    train_feat_path=train_feat_path,
                    test_feat_path=test_feat_path,
                    use_swa=USE_SWA,
                    swa_last_epochs=swa_last_epochs,
                )
                if result.returncode != 0:
                    print("  [ERROR] train.py failed:")
                    print(result.stderr[-3000:])
                    continue

                model_pt = self.find_model_pt(exp_id)
                if model_pt is None:
                    print(f"  [ERROR] model.pt not found for {exp_id} - skipping fold")
                    continue

                train_preds, train_trues = self.get_predictions(model_pt, train_path, train_feat_path)
                test_preds, test_trues = self.get_predictions(model_pt, test_path, test_feat_path)
                train_preds = np.asarray(train_preds, dtype=float)
                train_trues = np.asarray(train_trues, dtype=float)
                test_preds = np.asarray(test_preds, dtype=float)
                test_trues = np.asarray(test_trues, dtype=float)

                train_r2 = safe_r2(train_trues, train_preds)
                test_r2 = safe_r2(test_trues, test_preds)
                train_rmse = safe_rmse(train_trues, train_preds)
                test_rmse = safe_rmse(test_trues, test_preds)
                train_pr2 = safe_pearson_r2(train_trues, train_preds)
                test_pr2 = safe_pearson_r2(test_trues, test_preds)
                elapsed = time.time() - t0
                swa_start_epoch = max(0, final_epoch - swa_last_epochs) if USE_SWA else np.nan
                swa_num_models = min(final_epoch, swa_last_epochs) if USE_SWA else 0

                print(f"  Train R2={train_r2:.4f}  RMSE={train_rmse:.4f}  Pearson R2={train_pr2:.4f}")
                print(f"  Test  R2={test_r2:.4f}  RMSE={test_rmse:.4f}  Pearson R2={test_pr2:.4f}")

                summary_list.append({
                    "Repeat": repeat,
                    "Fold": fold_idx,
                    "FoldID": fold_id,
                    "InnerEpochs": ",".join(map(str, inner_epochs)),
                    "InnerMeanEpoch": int(np.mean(inner_epochs)) if inner_epochs else np.nan,
                    "BestEpoch": final_epoch,
                    "FinalEpoch": final_epoch,
                    "SWA_StartEpoch": swa_start_epoch,
                    "SWA_NumModels": swa_num_models,
                    "Use_SWA": USE_SWA,
                    "Train_R2": train_r2,
                    "Train_RMSE": train_rmse,
                    "Train_Pearson_R2": train_pr2,
                    "Test_R2": test_r2,
                    "Test_RMSE": test_rmse,
                    "Test_Pearson_R2": test_pr2,
                    "n_train": len(train_trues),
                    "n_test": len(test_trues),
                    "elapsed_s": round(elapsed, 1),
                })

                train_df = pd.DataFrame({
                    "Repeat": repeat,
                    "Fold": fold_idx,
                    "FoldID": fold_id,
                    "Dataset": "Train",
                    "SampleIdx": train_idx,
                    "DatasetIdx": df_full.loc[train_idx, "DatasetIdx"].values,
                    "Compound": df_full.loc[train_idx, "Compound"].values,
                    "SMILES": df_full.loc[train_idx, "SMILES"].values,
                    "SDFPath": df_full.loc[train_idx, "SDFPath"].values,
                    "Observed": train_trues,
                    "Predicted": train_preds,
                })
                test_df = pd.DataFrame({
                    "Repeat": repeat,
                    "Fold": fold_idx,
                    "FoldID": fold_id,
                    "Dataset": "Test",
                    "SampleIdx": test_idx,
                    "DatasetIdx": df_full.loc[test_idx, "DatasetIdx"].values,
                    "Compound": df_full.loc[test_idx, "Compound"].values,
                    "SMILES": df_full.loc[test_idx, "SMILES"].values,
                    "SDFPath": df_full.loc[test_idx, "SDFPath"].values,
                    "Observed": test_trues,
                    "Predicted": test_preds,
                })
                pred_frames.append(pd.concat([train_df, test_df], ignore_index=True))

                registry_index[(repeat, fold_idx)] = {
                    "Repeat": repeat,
                    "Fold": fold_idx,
                    "FoldID": fold_id,
                    "BestEpoch": final_epoch,
                    "FinalEpoch": final_epoch,
                    "SWA_StartEpoch": swa_start_epoch,
                    "SWA_NumModels": swa_num_models,
                    "Use_SWA": USE_SWA,
                    "Test_Pearson_R2": test_pr2,
                    "Test_R2": test_r2,
                    "ModelPath": model_pt,
                    "TrainFeaturesPath": str(train_feat_path) if train_feat_path else "",
                    "TestFeaturesPath": str(test_feat_path) if test_feat_path else "",
                    "FullFeaturesPath": str(full_feat_path) if full_feat_path else "",
                }

                pd.DataFrame(summary_list).to_excel(self.summary_path, index=False)
                pd.concat(pred_frames, ignore_index=True).to_excel(self.pred_path, index=False)
                pd.DataFrame(sorted(registry_index.values(), key=lambda r: (r["Repeat"], r["Fold"]))).to_excel(
                    self.registry_path, index=False
                )
                print(f"  [Checkpoint saved - {len(summary_list)}/{TOTAL_FOLDS} folds done]")

        summary_df = pd.DataFrame(summary_list)
        registry_df = pd.DataFrame(sorted(registry_index.values(), key=lambda r: (r["Repeat"], r["Fold"])))
        pred_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.read_excel(self.pred_path)
        if len(registry_df) != TOTAL_FOLDS:
            raise RuntimeError(f"Expected {TOTAL_FOLDS} saved fold models, found {len(registry_df)}.")

        print("\nBuilding cross-validation ensemble artifacts...")
        fold_weights = normalized_weights(registry_df["Test_Pearson_R2"].values)
        registry_df["Weight"] = fold_weights
        fold_pred_rows = []
        full_pred_matrix = []

        for row in registry_df.to_dict("records"):
            full_feat = row["FullFeaturesPath"] if self.use_tabular else None
            preds_full, trues_full = self.get_predictions(row["ModelPath"], self.full_dataset_csv, full_feat)
            preds_full = np.asarray(preds_full, dtype=float)
            full_pred_matrix.append(preds_full)
            fold_pred_rows.append(pd.DataFrame({
                "Source": "FullModel",
                "Repeat": int(row["Repeat"]),
                "Fold": int(row["Fold"]),
                "FoldID": int(row["FoldID"]),
                "Weight": float(row["Weight"]),
                "SampleIdx": np.arange(num_samples),
                "DatasetIdx": df_full["DatasetIdx"].values,
                "Compound": df_full["Compound"].values,
                "SMILES": df_full["SMILES"].values,
                "SDFPath": df_full["SDFPath"].values,
                "Observed": trues_full,
                "Predicted": preds_full,
            }))

        full_pred_matrix = np.asarray(full_pred_matrix, dtype=float)
        weighted_full_pred = np.average(full_pred_matrix, axis=0, weights=fold_weights)
        rank_full_pred = weighted_rank_ensemble(full_pred_matrix, fold_weights, target_y)

        repeat_oof_vectors = []
        repeat_records = []
        test_pred_df = pred_df[pred_df["Dataset"] == "Test"].copy()
        for repeat in range(N_REPEATS):
            rep_df = test_pred_df[test_pred_df["Repeat"] == repeat].copy().sort_values("SampleIdx")
            if rep_df["SampleIdx"].nunique() != num_samples:
                raise RuntimeError(f"Repeat {repeat} does not cover all samples in OOF predictions.")
            rep_preds = rep_df["Predicted"].to_numpy(dtype=float)
            rep_true = rep_df["Observed"].to_numpy(dtype=float)
            rep_weight = safe_pearson_r2(rep_true, rep_preds)
            repeat_oof_vectors.append(rep_preds)
            repeat_records.append({
                "Repeat": repeat,
                "OOF_R2": safe_r2(rep_true, rep_preds),
                "OOF_RMSE": safe_rmse(rep_true, rep_preds),
                "OOF_Pearson_R2": rep_weight,
            })

        repeat_oof_matrix = np.asarray(repeat_oof_vectors, dtype=float)
        repeat_weights = normalized_weights([r["OOF_Pearson_R2"] for r in repeat_records])
        weighted_oof_pred = np.average(repeat_oof_matrix, axis=0, weights=repeat_weights)
        rank_oof_pred = weighted_rank_ensemble(repeat_oof_matrix, repeat_weights, target_y)

        repeat_metrics_df = pd.DataFrame(repeat_records)
        repeat_metrics_df["Weight"] = repeat_weights

        ensemble_pred_df = df_full[["SampleIdx", "DatasetIdx", "Compound", "logk", "SMILES", "SDFPath"]].rename(
            columns={"logk": "Observed"}
        )
        ensemble_pred_df["WeightedFull30_Pred"] = weighted_full_pred
        ensemble_pred_df["RankFull30_Pred"] = rank_full_pred
        ensemble_pred_df["WeightedOOF6Repeat_Pred"] = weighted_oof_pred
        ensemble_pred_df["RankOOF6Repeat_Pred"] = rank_oof_pred

        ensemble_summary_df = pd.DataFrame([
            metric_row("WeightedFull30", target_y, weighted_full_pred),
            metric_row("RankFull30", target_y, rank_full_pred),
            metric_row("WeightedOOF6Repeat", target_y, weighted_oof_pred),
            metric_row("RankOOF6Repeat", target_y, rank_oof_pred),
        ])

        with pd.ExcelWriter(self.ensemble_path) as writer:
            ensemble_pred_df.to_excel(writer, sheet_name="SamplePredictions", index=False)
            registry_df[["FoldID", "Repeat", "Fold", "Test_Pearson_R2", "Weight", "Use_SWA"]].to_excel(
                writer, sheet_name="FoldWeights", index=False
            )
            repeat_metrics_df.to_excel(writer, sheet_name="RepeatOOFWeights", index=False)
            pd.concat(fold_pred_rows, ignore_index=True).to_excel(writer, sheet_name="FullModelPredictions", index=False)

        ensemble_summary_df.to_excel(self.ensemble_summary_path, index=False)

        total_elapsed = time.time() - total_start
        print(f"\n{'=' * 65}")
        print(f"{self.combo_name} - 30-fold results  (total time: {total_elapsed / 60:.1f} min)")
        print(f"{'=' * 65}")
        print(f"  Test R2 mean={summary_df.Test_R2.mean():.4f} median={summary_df.Test_R2.median():.4f}")
        print("Ensemble summary:")
        for row in ensemble_summary_df.to_dict("records"):
            print(f"  {row['Ensemble']:<20} R2={row['R2']:.4f} RMSE={row['RMSE']:.4f} Pearson R2={row['Pearson_R2']:.4f}")
        print(f"Summary     : {self.summary_path}")
        print(f"Predictions : {self.pred_path}")
        print(f"Ensemble    : {self.ensemble_path}")


def run_benchmark_v4(hydrogen_mode, aromatic_mode, modal, script_dir):
    KanoBenchmarkRunnerV4(hydrogen_mode, aromatic_mode, modal, script_dir).run()
