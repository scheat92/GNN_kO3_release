"""Benchmark combo: KANO / ImplicitH SDF / delocalized / Single-modal / v4.

v4 changes:
  - Dataset: FullDataset_ready_v4.xlsx (updated compound set)
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kano_benchmark_common_v4 import run_benchmark_v4


if __name__ == "__main__":
    run_benchmark_v4("ImplicitH", "delocalized", "Single", Path(__file__).resolve().parent)
