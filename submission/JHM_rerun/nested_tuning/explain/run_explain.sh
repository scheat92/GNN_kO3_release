#!/bin/bash
# refit (GPU) -> SME -> SHAP for the nested-tuned GINE models; resumable; log in run_explain.log
set -e
cd "$(dirname "$0")"
export BABEL_DATADIR=${BABEL_DATADIR:-$CONDA_PREFIX/share/openbabel/3.1.0} OMP_NUM_THREADS=1
PY=${PY:-python}   # run inside the ozone-parent-reanalysis environment
echo "=== refit $(date '+%F %T')"; $PY refit_save.py --dev cuda --K 48
echo "=== SME $(date '+%F %T')";   $PY run_sme_tuned.py
echo "=== SHAP $(date '+%F %T')";  $PY run_shap_tuned.py --jobs 4
echo "=== all done $(date '+%F %T')"
