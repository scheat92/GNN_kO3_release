# Figure 5 — caption

**Figure 5. Single-modal attribution loads more of the molecular reactivity onto
the reactive site.** For each compound with an identified reactive group
(n = 330), the maximum SME site attribution over its known reactive fragments is
plotted against the observed log kO₃, for the single-modal (orange) and
multi-modal (blue) GINE models (implicit-H, Kekulé). Solid lines are ordinary
least-squares fits; the dashed line marks the 1:1 relationship (y = x). Because
SME attributions are marginal quantities defined relative to a masking baseline,
a single-site attribution is not expected to equal the absolute log kO₃, and
both models therefore fall below the 1:1 line. The comparison is the point: the
single-modal model lies on a steeper slope (0.51 vs 0.44) and closer to the 1:1
line, attributing a larger share of each molecule's reactivity to the reactive
site, whereas the multi-modal model's site attributions are systematically more
diluted.

---
Notes / verification log:
- "Known reactive site" = the FG ids in each compound's `reactive_FG_ids`
  (from SamplePredictions); y = max `Attr_Mean` over those fragments.
- The strong original hypothesis (single-modal slope ≈ 1, points aligned on
  y = x) is NOT supported by the data: single-modal slope ≈ 0.51 and 92% of
  points sit below y = x (median gap −2.4 log units). Robust across subsets
  (single-reactive-site molecules: slope 0.63; phenol cohort: 0.69) — never ~1.
- Root cause: SME attributions carry a large, variable masking baseline
  (~1.7 ± 2.2); even the SUM of all fragment attributions tracks observed at
  slope 0.91 with intercept −1.37, so a single site is structurally below the
  absolute value. The supported claim is the COMPARATIVE one (single > multi),
  which the figure shows.
