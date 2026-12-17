# GNN-kO3: graph neural networks for aqueous ozone reactivity

Code, data and analysis outputs for the manuscript

> **Graph neural networks to predict trace organic contaminant aqueous ozone reactivity: Performance and
> modality-dependent graph sensitivity** (submitted to *Journal of Hazardous Materials*).
> Citation and archive DOI will be added on publication.

The models predict second-order rate constants of ozone with organic contaminants (log *k*O3) from the
molecular graph alone (single-modal) or from the graph plus nine molecular descriptors (multi-modal), and
explain the predictions with substructure masking (SME) and GradientSHAP.

This branch (`jhm-submission`) holds the analysis reported in the JHM manuscript. The earlier 432-record
release is on `master`.

## Main results

413 kinetic records (335 parent compounds), 6 × 5 repeated parent-grouped cross-validation (30 outer
folds; all species of one parent stay in the same fold), nested hyperparameter search, Nadeau–Bengio
corrected resampled t-test.

| Model | Mean test R² ± SD (30 folds) |
| --- | ---: |
| GINE multi-modal | 0.740 ± 0.083 |
| GINE single-modal | 0.729 ± 0.100 |
| GAT multi-modal | 0.726 ± 0.065 |
| MPNN single / multi-modal | 0.706 / 0.706 |
| KANO multi-modal | 0.641 ± 0.096 |
| Best conventional baseline (gradient boosting, descriptors + ECFP4) | 0.633 ± 0.075 |

Mean SME of 96 alkene fragments (log units): single-modal GINE 1.96, multi-modal GINE 0.82, multi-modal GINE
retrained without the aliphatic C=C-count descriptor 1.85.

## Layout

```
figures/JHM/                       one folder per manuscript figure (Figures 1-8, S1-S6, graphical abstract):
                                   plotting script, plotted values (csv) and the figure (png / pdf)
revisions/parent_grouped/
  JHM_CEJ_final_DB/final_DB.csv    the 413-record dataset (SMILES, log kO3, parent, sources)
  JHM_CEJ_final_DB/                dataset build, frozen five parent-grouped folds
                                   (results/split_manifest.csv), archived checkpoints
  JHM_CEJ_species_recovery/code/   model and featurization code (GINE training: evaluate_parent_gine.py),
                                   pinned environment (environment_revision.yml)
  JHM_analyses/                    source audit, external measurements, applicability domain
  endpoint_comparison/             408- and 407-record endpoint refits
  JHM_rerun/                       every analysis of the JHM manuscript (see its README):
    repeated_cv/                   6 x 5 parent-grouped partitions
    architecture_comparison/       GINE / MPNN / GAT, fixed template, early stopping
    kano_es/                       KANO under the same folds
    nested_tuning/                 nested hyperparameter search (main analysis), baselines,
                                   SME / SHAP of the tuned models (explain/)
    sme_cohorts/, shap_cohorts/    cohort-level SME and GradientSHAP, C=C-count ablation
    si_tables/                     SI table numbers
```

## Installation

```shell
conda env create -f revisions/parent_grouped/JHM_CEJ_species_recovery/code/environment_revision.yml
conda activate ozone-parent-reanalysis
export BABEL_DATADIR=$CONDA_PREFIX/share/openbabel/3.1.0 OMP_NUM_THREADS=1
```

KANO is not included. To re-run it, clone [KANO](https://github.com/HICAI-ZJU/KANO) with its pretrained
encoder and set `KANO_DIR`.

## Reproducing the figures

The stored outputs are enough to redraw every figure without training. From a figure folder:

```shell
cd figures/JHM/Figure_5_multi_vs_single
JHM_TUNED=1 python figure5_multi_vs_single.py
```

`JHM_TUNED=1` selects the nested-tuned models used in the manuscript; without it the scripts draw the
fixed-template sensitivity analysis. Figures 1 and 2 are schematics and are provided as drawings only.

## Re-running the analyses

The commands, run times and checks for every analysis are in
[revisions/parent_grouped/JHM_rerun/README.md](revisions/parent_grouped/JHM_rerun/README.md). The nested
search was run on a GPU; all other fits are CPU fits with fixed seeds (17 and 53).

Trained weights of the re-run (`*.pt`, about 1.3 GB) are not stored in Git; the scripts write them again
when re-run.

## License

Code: MIT License (see `LICENSE`). Data (`final_DB.csv` and the other csv/xlsx tables): CC BY 4.0. The
rate constants were compiled from the published studies cited in the manuscript and in
`revisions/parent_grouped/JHM_analyses/external_provenance/training_audit.csv`; please cite those sources
as well.
