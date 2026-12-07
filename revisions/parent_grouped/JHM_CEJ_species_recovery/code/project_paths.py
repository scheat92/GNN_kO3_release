"""Central path registry for the GNN-kO3 repository.

Every script locates the repository root by searching upwards for this file,
then imports the paths it needs from here. Nothing else hard-codes a path.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
FEATURE_DIR = DATA_DIR / "features"
MODELS_DIR = REPO_ROOT / "models"
EXPLAIN_DIR = REPO_ROOT / "explain"
FIGURES_DIR = REPO_ROOT / "figures"
RESULTS_ROOT = REPO_ROOT / "results"          # results_<TAG>/, results_<TAG>_FGs/, ...

# ── Dataset ──────────────────────────────────────────────────────────────────
FULLDATASET_V4_XLSX = DATA_DIR / "FullDataset_ready_v4.xlsx"   # 432 compounds, logk, SMILES

# ── Atomic feature table ────────────────────────────────────────────────────
ATOMIC_FEATURES_XLSX = FEATURE_DIR / "atomic" / "Atomic-features_JH_HW_Daphnia.xlsx"

# ── Graph assets (SDF per compound; file name = <safe_name>_<dataset_idx>.sdf)
DATASET2_V3_ASSET_MANIFEST_XLSX = FEATURE_DIR / "dataset" / "dataset2" / "asset_manifest_v3.xlsx"
DATASET2_V3_SDF_DIR = FEATURE_DIR / "graph" / "dataset2" / "sdf_implicitH_v3"
DATASET2_V3_SDF_EXPLICITH_DIR = FEATURE_DIR / "graph" / "dataset2" / "sdf_explicitH_v3"

# ── Quantum-chemical descriptors (GFN2-xTB) ─────────────────────────────────
DATASET2_V3_FUKUI_BY_INDEX_PKL = FEATURE_DIR / "fukui" / "dataset2_v3" / "fukui_minus_by_index.pkl"
HOMO_GLOBAL_PKL = FEATURE_DIR / "homo" / "global" / "homo_energies.pkl"
HOMO_DATASET2_V3_BY_INDEX_PKL = FEATURE_DIR / "homo" / "dataset2_v3" / "homo_by_index.pkl"

# Earlier (pre-v3) descriptor tables, still read by the KANO runner
DATASET2_FUKUI_BY_INDEX_PKL = FEATURE_DIR / "fukui" / "dataset2" / "fukui_minus_by_index.pkl"
HOMO_DATASET2_BY_INDEX_PKL = FEATURE_DIR / "homo" / "dataset2" / "homo_by_index.pkl"


def results_dir(tag: str) -> Path:
    """Training/explanation outputs of one run, e.g. results/results_GINE_ImplicitH_Kekule_Multi_v4."""
    return RESULTS_ROOT / f"results_{tag}"


def fg_results_dir(tag: str) -> Path:
    """FG profile + ensemble outputs of one run (results_<TAG>_FGs)."""
    return RESULTS_ROOT / f"results_{tag}_FGs"


def model_dir(tag: str) -> Path:
    """Folder holding <TAG>.py and mol_features_<TAG>.py, e.g. models/GINE/ImplicitH_Kekule/Multi."""
    hits = list(MODELS_DIR.rglob(f"{tag}.py"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one models/**/{tag}.py, found {hits}")
    return hits[0].parent
