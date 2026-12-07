# Parent-grouped aqueous ozone kinetics

The 413-record analysis and both endpoint refits use the full GINE model with charge-aware lone-pair counts. All species of a connectivity-defined parent share one outer fold. Each test R² below is the unweighted mean of five fold-level predictive R² values. RMSE and MAE are in log₁₀ rate units.

| Training data | Parents | Mean test R² | Mean test RMSE | MAE over 56 external conditions |
| --- | ---: | ---: | ---: | ---: |
| [413 records](JHM_CEJ_final_DB/final_DB.csv) | 335 | 0.692 | 1.334 | 1.130 |
| [408 records](endpoint_comparison/results/408/Ozone_DB_408.csv) | 332 | 0.673 | 1.374 | 1.132 |
| [407 records](endpoint_comparison/results/407/Ozone_DB_407.csv) | 332 | 0.681 | 1.354 | 1.114 |

Both refits exclude tetrazole, cis- and trans-2-butene-1,4-dial, and cis-2-butene-1,4-diol. The 408-record version drops the mixed-source trans-cinnamate anion entry and retains the direct measurement of 890,000 M⁻¹ s⁻¹ at pH 7 and 20 °C. The 407-record version drops both anion entries. Both retain neutral cinnamic acid and inherit the surviving parents’ original fold assignments. On the same 407 test records, the difference in mean R² for the 407- and 408-record fits is +0.008 (paired parent-bootstrap 95% interval −0.012 to +0.029). [Endpoint decisions](endpoint_comparison/results/endpoint_decisions.csv) · [Common-record comparison](endpoint_comparison/results/paired_R2_differences.csv)

## Data and model outputs

- [Training provenance](JHM_analyses/external_provenance/training_audit.csv) and [duplicate groups](JHM_analyses/external_provenance/duplicate_groups.csv) document source tracing for the 413-record analysis, including unresolved or disputed measurements.
- [Split manifest for 413 records](JHM_CEJ_final_DB/results/split_manifest.csv), [408 records](endpoint_comparison/results/408/split_manifest.csv) and [407 records](endpoint_comparison/results/407/split_manifest.csv). Each refit directory includes the fold checkpoints, inner partitions and held-out predictions.
- [External measurement bank](JHM_analyses/external_provenance/External_measurement_bank_219.csv) contains 219 additional observations for 205 parents. The external benchmark uses the initial 25 observations and 31 of the new observations, for a total of 56 conditions across 29 parents. The remaining 188 measurements await chemical-state assignment.
- [External predictions across datasets](endpoint_comparison/results/external_56_predictions.csv) and [fold-specific electronic-site applicability-domain scores for the 413-record model](JHM_analyses/external_provenance/external_AD_folds.csv). Applicability-domain and masking results correspond to the dataset on which their models were fitted.

## Reproduce

From the repository root, use the pinned Conda environment in [environment_revision.yml](JHM_CEJ_species_recovery/code/environment_revision.yml). Recorded package versions, seeds and manifest checksum are in [fit_environment.json](JHM_CEJ_final_DB/results/fit_environment.json). Set `BABEL_DATADIR` to your Open Babel data directory if it is not detected automatically.

```shell
cd revisions/parent_grouped
conda env create -f JHM_CEJ_species_recovery/code/environment_revision.yml
conda activate ozone-parent-reanalysis
python JHM_analyses/run_jhm.py verify
python JHM_analyses/run_jhm.py figures --figure-dir reproduced_figures
```

The verification command replays the archived checkpoints and regenerates diagnostic tables. The figures command writes the publication figures and the external error plot. To train the two endpoint refits from the same model implementation and evaluate the 56 external conditions, run the following from `revisions/parent_grouped`.

```shell
cd endpoint_comparison
python refit_endpoints.py ../JHM_CEJ_final_DB replay_results --jobs 5
python paired_comparison.py ../JHM_CEJ_final_DB replay_results
python compare_external.py ../JHM_CEJ_final_DB ../JHM_analyses/external_provenance replay_results
```

## Original measurement sources

The archived features, folds, weights and experimental endpoints support model replay directly. To repeat the raw-source curation, save the [Wang source workbook at its pinned upstream revision](https://github.com/ML-oxi/ML-O3-reaction-kinetics/blob/ef5acf20b45de7ad6c132970cc858db14e30ee0f/Source%20data%20and%20dataset%20information.xlsx) as `JHM_CEJ_DB_expansion/wang_source.xlsx`. Its SHA-256 is `d8898ef4d14c8aae9b588bca69740eb410f9260d4549eeaaeedd5176e95556ae`. Additional source-reconciliation steps and the author ledger required for that audit are described in [the analysis notes](README_JHM.txt).

