# Figure 3.1 — caption

**Figure 3.1. Out-of-fold predictive performance of single-modal and multi-modal
models across four GNN architectures.** Markers show the out-of-fold
coefficient of determination (R²; panel A) and root-mean-square error (RMSE, in
log kO₃ units; panel B) of the repeat-weighted ensemble for each architecture
(GINE, GAT, MPNN, KANO) in its single-modal (graph-only; orange) and multi-modal
(graph + tabular descriptors; blue) configuration. Both metrics are pooled over
a 6×5 repeated nested cross-validation (30 folds; n = 432 compounds), and error
bars denote bootstrap 95% confidence intervals (10,000 resamples) of the pooled
out-of-fold predictions. All models share the same implicit-hydrogen, Kekulé
graph representation and identical cross-validation splits.

---
Notes:
- Accuracy comparison and paired-fold statistics (multi-modal vs single-modal:
  GINE out-of-fold R² 0.814 vs 0.798; mean ΔR² = 0.020; paired t-test p = 0.016;
  Cohen's d_z = 0.47; 19/30 folds) moved to the §3.1 body text.
- Terminology: standard English is "single-modal"/"unimodal" and "multi-modal";
  the figure legend and the text now both use "Single-modal"/"Multi-modal".
- RMSE units assumed to be log kO₃ (the regression target scale); adjust the
  caption if the target is scaled differently.
