#!/bin/bash
# Nested search + refit for all six configurations on the GPU, one after another (resumable).
set -e
cd "$(dirname "$0")"
export BABEL_DATADIR=${BABEL_DATADIR:-$CONDA_PREFIX/share/openbabel/3.1.0} OMP_NUM_THREADS=1
PY=${PY:-python}   # run inside the ozone-parent-reanalysis environment
for c in GINE_full GINE_graph MPNN_full MPNN_graph GAT_full GAT_graph; do
  echo "=== $c search $(date '+%F %T')"
  $PY tune.py search $c --dev cuda --K 48
  if [ ! -f results/$c/test_predictions.csv ]; then
    echo "=== $c refit $(date '+%F %T')"
    $PY tune.py refit $c --dev cuda --K 48
  fi
done
echo "=== all done $(date '+%F %T')"
