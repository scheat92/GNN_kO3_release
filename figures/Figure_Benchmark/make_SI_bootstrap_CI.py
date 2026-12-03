"""Generate a standalone Word (.docx) SI note describing the bootstrap 95% CI
used in Figure 3.1, with NATIVE Word equations (OMML).

LaTeX math is converted to native, editable Word equations via pandoc
(pypandoc-binary bundles the pandoc executable); body font is then set to
Times New Roman. Run with the k_pred env (python-docx + pypandoc-binary)."""
# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import os

import pypandoc
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "SI_Bootstrap_CI_Figure3_1.docx")
FONT = "Times New Roman"

MD = r"""
# Bootstrap confidence intervals for the benchmark metrics (Figure 3.1)

For each architecture and modality, performance was summarised from the
$n = 432$ paired out-of-fold (OOF) predictions $\{(y_i, \hat{y}_i)\}_{i=1}^{n}$,
where $y_i$ is the observed $\log k_{\mathrm{O_3}}$ and $\hat{y}_i$ is the
weighted repeated-OOF ensemble prediction (WeightedOOF6Repeat). The point
estimates shown as markers are the coefficient of determination and the
root-mean-square error:

$$R^{2}=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2},
\qquad \bar{y}=\frac{1}{n}\sum_{i=1}^{n}y_i$$

$$\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}$$

Uncertainty was quantified by a nonparametric case (paired) bootstrap. For each
replicate $b = 1, \dots, B$ ($B = 10{,}000$), $n$ indices were drawn
independently and uniformly from $\{1, \dots, n\}$ with replacement, yielding a
resampled set of prediction pairs. The statistic $\hat{\theta}^{(b)}$ (either
$R^{2}$ or RMSE) was recomputed on each resample using the formulas above, with
the total sum of squares in $R^{2}$ evaluated against the replicate-specific
mean $\bar{y}^{(b)}$. The reported 95% confidence interval is the percentile
interval

$$\mathrm{CI}_{95\%}(\theta)=\left[\,\hat{\theta}^{*}_{(2.5)},\ \hat{\theta}^{*}_{(97.5)}\,\right]$$

i.e. the 2.5th and 97.5th percentiles of the empirical bootstrap distribution
$\{\hat{\theta}^{(b)}\}_{b=1}^{B}$. $R^{2}$ and RMSE were computed from a single
shared set of bootstrap indices (so both metrics derive from identical
resamples), and the random-number generator was seeded (seed = 12345) so the
intervals are exactly reproducible. The marker point estimates are read from the
cross-validation ensemble summary and coincide with recomputation on the full
sample.
"""

# LaTeX math -> native Word equations (OMML)
pypandoc.convert_text(MD, to="docx", format="markdown",
                      outputfile=OUT, extra_args=["--standalone"])

# Set body/heading font to Times New Roman (leaves OMML math in Cambria Math)
doc = Document(OUT)
for st in doc.styles:
    try:
        if st.name in ("Normal", "Body Text", "First Paragraph", "Compact"):
            st.font.name = FONT; st.font.size = Pt(11)
            st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        elif st.name.startswith("Heading"):
            st.font.name = FONT; st.font.size = Pt(13); st.font.bold = True
            st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    except Exception:
        pass
for p in doc.paragraphs:
    for r in p.runs:
        r.font.name = FONT
        if r._element.rPr is not None:
            r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
doc.save(OUT)
print(f"Saved: {OUT}")
