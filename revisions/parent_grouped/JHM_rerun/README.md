# Re-run for the JHM submission

Everything in this folder was produced on one machine with the pinned environment in
[environment_revision.yml](../JHM_CEJ_species_recovery/code/environment_revision.yml)
(Python 3.9.23, torch 2.4.0, PyG 2.6.1; CPU only, one thread per fit). The training code,
the 413-record dataset and the frozen five parent-grouped folds are those of
[JHM_CEJ_final_DB](../JHM_CEJ_final_DB). Nothing outside this folder was changed.

Run every command with:

```shell
conda activate ozone-parent-reanalysis
export BABEL_DATADIR=$CONDA_PREFIX/share/openbabel/3.1.0 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
```

`CUDA_VISIBLE_DEVICES=""` is required when the CUDA build of torch is installed: forked fold
workers otherwise fail with a CUDA initialization error. All fits are CPU fits except the nested
search and its refits in `nested_tuning/`, which ran on a GPU (not bit-reproducible; see
`nested_tuning/summarize_tuning.py`).

Trained model weights (`*.pt`, about 1.3 GB) are not stored in Git; every script writes them again
when re-run. The summary tables, per-fold predictions and explanation outputs used for the figures are
included.

## Why a full re-run

Retraining with identical code, data, folds and seeds on different hardware does not reproduce
the archived weights bit for bit: the selected epochs were identical, but held-out predictions
differed (r = 0.993, median |Δ| = 0.13 log units; mean test R² 0.692 → 0.691 for the full model,
0.693 → 0.676 for graph only). Inference from the archived checkpoints does reproduce exactly
(max deviation 4.8 × 10⁻⁷). To keep every reported number on one set of fitted models, the
whole pipeline was re-run here.

## rerun_413

Output of `python reproduce.py --jobs 4`, run in a separate copy of `JHM_CEJ_final_DB`
(17 min on 4 cores). `results/` and `comparison_389_corrected/` have the same layout as the
archived folders, checkpoints included.
[compare_archived_vs_rerun.csv](rerun_413/compare_archived_vs_rerun.csv) lists the key numbers
side by side ([compare_full.py](rerun_413/compare_full.py)). No conclusion changed direction or
significance; for example the alkene-minus-control masking shift of the C=C-ablated over the full
model is +0.77 (archived +0.72).

## repeated_cv

Six repeats of five parent-grouped folds (30 outer folds) with the archived training settings
(epoch candidates 80/160 chosen on a 20 % parent-grouped inner split, SWA 30, seeds 17 and 53).

- Repeat 0 is the frozen partition. Its fits are the ones in `rerun_413/results` (identical
  predictions, max |Δ| = 5 × 10⁻¹⁵), so they are not stored twice; pass `../rerun_413/results`
  as the repeat-0 directory.
- Repeats 1–5 use the released assignment rule (greedy row-count balance over parents, outcome
  never read) with the hash tie-break seed set to 20261204 + 1000·r, and inner-split seed
  912 + fold + 1000·r. Fold sizes are 82–83 records in every repeat.

```shell
cd repeated_cv
python make_repeats.py manifests                      # rebuilds the six manifests
python run_repeat.py 1 runs/repeat1 --jobs 4          # one repeat, about 4.5 min
python summarize_rcv.py ../rerun_413/results summary  # tables below
```

Primary metric: mean ± SD of the 30 test-fold scores; no rank aggregation. Model comparisons use
the Nadeau–Bengio corrected resampled t-test (variance × (1/30 + n_test/n_train)).
`mean_of_six_predictions.csv` (per-record mean of the six held-out predictions) is for parity plots.

| Model | Mean test R² ± SD | Mean RMSE | Repeat means |
| --- | ---: | ---: | ---: |
| GINE + 9 descriptors | 0.713 ± 0.082 | 1.289 | 0.690–0.741 |
| GINE graph only | 0.677 ± 0.078 | 1.373 | 0.654–0.697 |
| GINE, C=C count removed | 0.714 ± 0.079 | 1.287 | 0.682–0.734 |
| RF, descriptors | 0.580 ± 0.077 | 1.571 | 0.559–0.604 |
| RF, ECFP4 | 0.338 ± 0.130 | 1.973 | 0.309–0.365 |

| Comparison | ΔR² [95 % CI] | Corrected p |
| --- | ---: | ---: |
| full − graph only | +0.036 [−0.010, 0.082] | 0.12 |
| C=C removed − full | +0.001 [−0.037, 0.040] | 0.94 |
| full − RF descriptors | +0.133 [0.032, 0.234] | 0.011 |

## early_stopping_sensitivity

Tests whether the 80/160 epoch candidates under-train the model. `early_stopping.patch` changes
only the epoch choice in `evaluate_parent_gine.py` (up to 3,000 epochs, patience 300 on the
inner split; SWA 50); apply it to a copy, never to the released file. On the frozen five folds,
mean test R² changed by +0.022 [−0.013, 0.056] (full) and +0.028 [−0.004, 0.061] (graph only),
while train R² rose to 0.98 (train–test gap 0.20 → 0.27). The archived settings are kept for the
main analysis; this is reported as a sensitivity analysis. `learning_curve_f0.png` shows the
inner-validation curve for outer fold 0.

## Main training rule changed to early stopping (JHM revision)

The sensitivity analysis above was extended to all six models and all 30 folds
(`architecture_comparison/`, below). Every model chose budgets far above 160 epochs (median 414–712),
so the 80/160 candidates under-trained all of them. Early stopping is therefore the main rule from here
on; the 80/160 results above are kept for comparison only.

## rerun_413_es

The whole pipeline (`python reproduce.py --jobs 4`, 70 min on 4 cores) re-run in a separate copy of
`JHM_CEJ_final_DB` + `JHM_CEJ_species_recovery` with two changes, both applied to the copy only:

- `../early_stopping_sensitivity/early_stopping.patch` on `evaluate_parent_gine.py` (epoch budget by early
  stopping on the inner parent-grouped split, up to 3000 epochs, patience 300; SWA 50).
- `nested_features_es.patch` on `nested_features.py`: the nested descriptor-count search called the
  80/160 selection directly; it now uses the same early-stopping selection.

The 90 % prediction-interval model in `review_controls.py` keeps its pre-specified fixed 80 epochs,
because its calibration parents are the inner validation parents that early stopping would read; it now
averages the last 50 instead of 30 epochs (SWA is a global setting). Coverage 0.935 (was 0.939).

Checkpoint replay passes (max deviation 4.8 × 10⁻⁷), and the held-out predictions equal
`../early_stopping_sensitivity/results` (max |Δ| = 8 × 10⁻¹⁵).
[compare_80_160_vs_es.csv](rerun_413_es/compare_80_160_vs_es.csv) lists the key numbers under both rules
(`rerun_413/compare_full.py rerun_413/results rerun_413_es/results ...`). Highlights: 5-fold R² 0.691 → 0.714
(full) and 0.676 → 0.721 (graph only); alkene masking contrast no_CC − full 0.84 → 1.13 (all incident bonds);
external MAE lower for both models in every panel except Rath (graph only).

## architecture_comparison

GINE, MPNN and GAT, each multi-modal (graph + 9 descriptors) and single-modal (graph only), on the 30
repeated parent-grouped folds. One shared template (two convolutions, mean|max pool, [descriptors], MLP);
only the convolution differs (`run_arch.py`).

- `runs/`, `summary/`: 80/160 rule (`run_arch.py`, `summarize_arch.py`).
- `early_stopping/`: early-stopping rule (`run_arch_es.py`, `summarize_arch_es.py`); GINE repeat 0 is
  `../early_stopping_sensitivity/results`. `early_stopping/summary/` feeds JHM Figures 4 and 5.

| Model (early stopping) | Mean test R² ± SD | Mean RMSE |
| --- | ---: | ---: |
| GINE multi-modal | 0.752 ± 0.089 | 1.190 |
| GINE single-modal | 0.731 ± 0.081 | 1.246 |
| MPNN single-modal | 0.730 ± 0.075 | 1.252 |
| MPNN multi-modal | 0.718 ± 0.076 | 1.277 |
| GAT multi-modal | 0.703 ± 0.084 | 1.312 |
| GAT single-modal | 0.695 ± 0.081 | 1.330 |

No multi- vs single-modal difference and no between-architecture difference is significant after the
Nadeau–Bengio correction (`early_stopping/summary/corrected_tests_es.csv`; e.g. GINE multi − single
+0.021, p = 0.48; GINE − GAT multi-modal +0.049, p = 0.16).

## sme_cohorts

Cohort-level substructure masking for JHM Figure 6, held-out models only.

- `train_no_cc.py no_cc_runs`: GINE_no_CC for repeats 1–5 with the GINE_full early-stopping budget of each
  fold (repeat 0 fold 0 refit reproduces the stored predictions exactly).
- `sme_cohorts.py`: original SME masking rule (instance atoms out of both pools, internal edges removed,
  descriptors fixed), original fragment SMARTS and cohort-defining groups; each species masked only with
  its 12 held-out models (6 repeats × 2 seeds). Intact predictions are checked against the stored held-out
  predictions. Outputs in `results/`; `sme_cohort_contrasts.csv` has parent-cluster bootstrap CIs.

Alkene: multi − single −0.56 [−0.71, −0.43]; C=C count removed − full +0.69 [0.53, 0.85], the only
sizeable change in panel (b).

## nested_tuning/baselines

Conventional baselines for SI Table S18 (Reviewer 1, comment 3): random forest, RBF-kernel SVR and gradient
boosting (scikit-learn 1.6.1) on the nine descriptors, ECFP4 (radius 2, 2,048 bits) or both, on the same 30
parent-grouped folds and inner split as the GNN search (13 candidates per fold, refit on the training fold;
RF/GB averaged over seeds 17 and 53).

- `baselines.py`: runs the 270 jobs (resumable) → `results/fold_metrics.csv`, `selected.csv`, `trials.csv`.
- `summarize_baselines.py`: `summary_baselines.csv`, `tests_vs_gine.csv` (corrected resampled t-test,
  GINE − baseline), `selected_params.csv`.

Best baseline GB on descriptors + ECFP4, R² 0.633 ± 0.075 (GINE multi-modal 0.740 ± 0.083; ΔR² +0.107,
p = 0.063); every other baseline is below both GINE configurations at corrected p ≤ 0.044.

SI tables S13–S19 are numbered by first citation in the main text: S13 search space, S14 selected
hyperparameters, S15 fixed template, S16 training settings, S17 benchmark, S18 baselines, S19 paired GINE
comparisons.

## nested_tuning (main analysis of the JHM manuscript)

Nested hyperparameter search for GINE, MPNN and GAT (multi- and single-modal) on the 30 repeated
parent-grouped folds; KANO is fine-tuned under the same folds in `../kano_es`. Per outer fold, 13 trials
(the fixed template plus 12 random draws of width, batch size, learning rate, dropout and, for GAT, heads)
are trained with the early-stopping rule on the inner parent-grouped split; the trial with the lowest inner
validation RMSE is refit on the whole outer training fold (seeds 17 and 53, SWA over the last 50 epochs).
The outer test fold is never read during the search. Details are in the docstring of `tune.py`.

```shell
cd nested_tuning
bash run_all.sh                     # search + refit, all six configurations (GPU; resumable)
python summarize_tuning.py          # results/summary/: fold metrics, selected hyperparameters
python tuned_tables.py              # SI Tables S17 and S19 (files keep the draft names table_s15/s16)
bash explain/run_explain.sh         # refit with stored weights, then SME and SHAP (Figures 6-8, S2-S6)
bash explain/make_figures.sh        # figure inputs, then Figures 4-8 (JHM_TUNED=1)
python explain/manuscript_numbers.py
```

`test_pop.py`, `test_store.py`, `test_train.py` and `explain/test_export.py` check that the batched
population trainer (`pop.py`) gives the same predictions and training path as the reference PyG models.

| Model (nested-tuned) | Mean test R² ± SD | Mean RMSE |
| --- | ---: | ---: |
| GINE multi-modal | 0.740 ± 0.083 | 1.225 |
| GINE single-modal | 0.729 ± 0.100 | 1.245 |
| GAT multi-modal | 0.726 ± 0.065 | 1.264 |
| MPNN single-modal | 0.706 ± 0.078 | 1.306 |
| MPNN multi-modal | 0.706 ± 0.090 | 1.305 |
| GAT single-modal | 0.650 ± 0.102 | 1.424 |
| KANO multi-modal | 0.641 ± 0.096 | 1.447 |
| KANO single-modal | 0.636 ± 0.104 | 1.453 |

Paired comparisons with the Nadeau–Bengio corrected resampled t-test are in
`results/summary/pairwise_corrected_tests.csv` (e.g. GINE multi − single +0.011, p = 0.82).
