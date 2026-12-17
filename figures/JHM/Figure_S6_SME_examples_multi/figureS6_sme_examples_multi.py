"""JHM Figure S6: SME of the multi-modal GINE for the six example contaminants of Figure 8.

Same drawing code, compounds and rules as figures/JHM/Figure_8_SME_examples/figure8_sme_examples.py,
with the multi-modal model (GINE_full) in place of the single-modal one:
    log k_pred  mean of the six held-out GINE_full predictions (Figure 5a, multi-modal points)
    SME         mean over the 12 held-out GINE_full models; descriptors are kept as they are
Writes figureS6_sme_examples_multi.{png,pdf}, figureS6_values.csv and figureS6_candidates.csv here.

usage: python figureS6_sme_examples_multi.py [--original | row_id ...]   (as for Figure 8)
"""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "Figure_8_SME_examples" / "figure8_sme_examples.py"
spec = importlib.util.spec_from_file_location("figure8_sme_examples", SRC)
F8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F8)

F8.MODEL = "GINE_full"
F8.HERE = HERE
F8.OUT_STEM = HERE / "figureS6_sme_examples_multi"
F8.VALUES_STEM, F8.CANDIDATES_CSV = "figureS6_values", "figureS6_candidates.csv"
if os.environ.get("JHM_TUNED") == "1":   # F8 has already switched SME/PRED to the tuned models
    F8.OUT_STEM = HERE / "figureS6_sme_examples_multi_tuned"
    F8.VALUES_STEM, F8.CANDIDATES_CSV = "figureS6_values_tuned", "figureS6_candidates_tuned.csv"

if __name__ == "__main__":
    F8.main()
