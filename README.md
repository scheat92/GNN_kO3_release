# GNN-kO3

Graph neural networks for predicting second-order rate constants of ozone
reactions with organic micropollutants (log *k*<sub>O3</sub>), with
substructure-level explanations (SHAP / Integrated Gradients / Substructure
Mask Explanation, SME).

> Paper: _citation to be added_  ·  Archived weights & full outputs: _Zenodo DOI to be added_

## Parent-grouped ozone kinetics revision

[Code, datasets, trained weights and reproduction commands](revisions/parent_grouped/README.md) are available for the 413-record parent-grouped analysis and the 408- and 407-record endpoint comparisons. The original 432-record release is described below.

## Repository layout

```
project_paths.py            every path used by the code is defined here
data/
  FullDataset_ready_v4.xlsx 432 compound/speciation entries: Compound, logk, SMILES
  features/                 SDF graphs (implicit/explicit H), atomic table,
                            GFN2-xTB HOMO and Fukui(-) descriptors
models/
  {GINE,GAT,GNN,KANO}/{ImplicitH,ExplicitH}_{Kekule,delocalized}/{Multi,Single}/
                            training scripts (<TAG>.py) + featurisers (mol_features_<TAG>.py)
  GINE/ImplicitH_Kekule/Multi/*_v5.py   ablated multi-modal model (Fig. 4b, SI)
  KANO/kano_benchmark_common_v4.py      shared KANO runner
  baselines/{ECFP,MACCS}/               fingerprint + XGBoost / RF baselines
explain/
  <TAG>/                    SHAP/IG, true SME, cohort reclassification, explanation figures
  sme_comparison/           Single- vs Multi-modal and full vs ablated SME statistics
figures/                    scripts/notebooks that build every manuscript figure & SI table
utils/                      featurisation, FG/cohort rulebook (FG_SMARTS_RULEBOOK_v4.md),
                            experiment tracker
results/                    outputs of all runs (see "Results" below)
```

A run is identified by its **tag** `<ARCH>_<H>_<AROMATICITY>_<MODALITY>_<VERSION>`,
e.g. `GINE_ImplicitH_Kekule_Multi_v4`. `GNN` is the edge-conditioned MPNN
(labelled "MPNN" in the paper). `Multi` = graph + tabular descriptors;
`Single` = graph only. The model analysed in the paper is
**`GINE_ImplicitH_Kekule_{Multi,Single}_v4`**.

## Installation

```bash
conda env create -f environment.yml
conda activate gnn_ko3
```

KANO is not vendored. To re-run the KANO benchmark, clone
[KANO](https://github.com/HICAI-ZJU/KANO) with its pretrained checkpoint
(`dumped/pretrained_graph_encoder/original_CMPN_0623_1350_14000th_epoch.pkl`)
into `external/KANO`, or set `KANO_DIR=/path/to/KANO`.

Scripts can be launched from any working directory; each one locates the
repository root via `project_paths.py`.

## Reproducing the paper

**Figures only (no training needed).** The light-weight summaries in
`results/` are enough to rebuild every figure:

```bash
python figures/Figure_SHAP_by_cohort/Figure8_SHAP_heatmap_Multi_Single.py
jupyter nbconvert --to notebook --execute --inplace figures/Figure_Benchmark/Figure3_1_OOF_R2_benchmark.ipynb
# ... likewise for the other scripts/notebooks in figures/
```

**Full pipeline** for one tag (shown for `GINE_ImplicitH_Kekule_Multi_v4`):

```bash
TAG=GINE_ImplicitH_Kekule_Multi_v4
# 1. 6×5-fold repeated CV with nested hyperopt, SWA, ensembles  -> results/results_$TAG{,_FGs}/
python models/GINE/ImplicitH_Kekule/Multi/$TAG.py
# 2. GradientSHAP + Integrated Gradients (per atom / per feature)
python explain/$TAG/shap_ig_$TAG.py
# 3. assign FG cohorts with rulebook v4
python explain/$TAG/reclassify_fg_cohorts_$TAG.py
# 4. true SME (Wu et al., Nat. Commun. 2023) and per-compound renderings
python explain/$TAG/sme_true_$TAG.py
python explain/$TAG/sme_render_all_compounds_from_shap_ig_$TAG.py --method true
# 5. explanation figures
python explain/$TAG/shap_heatmap_FG_$TAG.py
# 6. cross-model SME statistics used by Fig. 4
python explain/sme_comparison/SME_FG_Comparison_GINE_Kekule_Single_vs_Multi_v4/compare_sme_fg_single_vs_multi.py
```

Each training script appends its metrics to `results/experiments.csv`.

## Results

`results/results_<TAG>/` and `results/results_<TAG>_FGs/` hold, per run:

| Kept in git | Archived on Zenodo only |
|---|---|
| `*_Results_Summary.xlsx` (30 folds), `*_Results_Prediction.xlsx`, `Fold_Model_Registry.xlsx`, `best_params_global.json` | `fold_models/` (`.pth` weights), `fold_norms/`, `fold_scalers/`, `fold_meta/` |
| `CrossValidation_Ensemble_{Summary,Predictions}.xlsx`, `FG_Profile_*` | `shap_raw_peratom/`, `ig_raw_peratom/`, `*.pkl` |
| `shap_values_{oof,full}_<TAG>.xlsx`, `ig_values_*`, `sme_local_*_true_*.{csv,xlsx}` | per-compound SME renderings (`*_individual_all_compounds_*/`) |

To re-run explanation steps (2–5) without retraining, download the Zenodo
archive and extract it over `results/`.

## License

_To be added._
