#!/bin/bash
# After run_explain.sh: tuned figure inputs, then Figures 4-8 (tuned) with JHM_TUNED=1
cd "$(dirname "$0")"
export BABEL_DATADIR=${BABEL_DATADIR:-$CONDA_PREFIX/share/openbabel/3.1.0} OMP_NUM_THREADS=1 JHM_TUNED=1
PY=${PY:-python}   # run inside the ozone-parent-reanalysis environment
$PY figure_data.py || { echo "FIGURES FAILED: figure_data"; exit 1; }
F=../../../../../figures/JHM
for s in Figure_4_architectures/figure4_architectures.py Figure_5_multi_vs_single/figure5_multi_vs_single.py \
         Figure_6_SME/figure6_sme_cohorts.py Figure_6_SME/figure6_sme_cohorts_abc.py \
         Figure_7_SHAP/figure7_shap_heatmap.py Figure_8_SME_examples/figure8_sme_examples.py; do
  echo "--- $s"; (cd $F/$(dirname $s) && $PY $(basename $s)) || echo "FIGURE ERROR $s"
done
echo "FIGURES DONE $(date '+%F %T')"
