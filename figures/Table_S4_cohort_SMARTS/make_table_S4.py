"""Generate Table S4 (functional-group SMARTS per ozone-reactive cohort) as a
Word .docx, reflecting the rulebook v0.5 (rulebook_v4) cohort classification.
SMARTS are read straight from utils.fg_profiler.FG_DICT so they are always
current. Run with the k_pred env (python-docx)."""
# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import os
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as WAP
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = str(REPO_ROOT)
sys.path.insert(0, ROOT)
from utils.fg_profiler import FG_DICT, RULEBOOK_VERSION  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Table_S4_cohort_SMARTS.docx")
TEXT_FONT, MONO_FONT = "Times New Roman", "Consolas"
HEADER_FILL = "B8CCE4"

# Cohort (priority order, top->bottom) -> [(FG_id, display functional-group name)]
COHORTS = [
    ("Phenol / phenoxide", [(1, "Phenol"), (2, "Phenoxide")]),
    ("Arylamine", [(3, "Arylamine (primary/secondary)"), (4, "Arylamine (tertiary)"),
                   (23, "Indole-like")]),
    ("Alkylamine", [(5, "Alkylamine (primary/secondary)"), (6, "Alkylamine (tertiary)")]),
    ("Aryl ether", [(25, "Aryl alkoxy")]),
    ("Aliphatic S", [(13, "Thiol"), (12, "Thioether / sulfide")]),
    ("Alkene", [(15, "Alkene")]),
    ("Heteroaromatic", [
        (24, "Furan-like (5-membered O)"),
        (30, "Pyrrole-like (5-membered NH)"),
        (8, "Azole / 5-membered hetero-ring (thiazole, thiophene, oxazole, …)"),
        (9, "Imidazole-like (5-membered, N–C–N)"),
        (10, "Oxazole-like (5-membered, O–C–N)"),
        (11, "Pyridine / diazine N (6-membered)"),
        (31, "Pyranone / pyrylium (6-membered aromatic O/S)"),
        (14, "Heteroaryl N (fallback)"),
    ]),
    ("Others (non-reactive)", [(None, "None of the above patterns matched")]),
]
COL_W = (Inches(1.45), Inches(2.35), Inches(2.95))


def set_font(run, font=TEXT_FONT, size=9, bold=False):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def borders(cell, sz=4, color="808080"):
    tcPr = cell._tc.get_or_add_tcPr()
    tb = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), color)
        tb.append(e)
    tcPr.append(tb)


def vcenter(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    v = OxmlElement("w:vAlign"); v.set(qn("w:val"), "center"); tcPr.append(v)


def fill(cell, text, font=TEXT_FONT, size=9, bold=False, align=WAP.LEFT):
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
    set_font(p.add_run(text), font=font, size=size, bold=bold)
    borders(cell); vcenter(cell)


# --- build document ----------------------------------------------------------
doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(0.8)

cap = doc.add_paragraph()
cap.paragraph_format.space_after = Pt(8)
set_font(cap.add_run("Table S4. "), bold=True, size=10)
set_font(cap.add_run(
    "Functional-group SMARTS patterns and the ozone-reactive cohort each "
    "defines (FG rulebook v0.5). Functional groups were detected by SMARTS "
    "matching in RDKit, and each compound was assigned to the highest-priority "
    "cohort (listed top to bottom) for which at least one member pattern "
    "matched; compounds matching none of these patterns were assigned to the "
    "‘others’ cohort. The ‘heteroaromatic’ cohort comprises aromatic "
    "heterocycles only: carbocyclic polycyclic aromatics (e.g., naphthalene) and "
    "ring-carbonyl pseudo-aromatics (e.g., uracil, coumarin, vinylene carbonate) "
    "do not match these patterns and fall to ‘others’. Compounds matching both "
    "phenol/phenoxide and arylamine patterns (n = 1) were treated as a "
    "mixed-motif case and excluded from the group-resolved analysis."),
    size=10)

rows = [(c, fg, name) for c, members in COHORTS for (fg, name) in members]
t = doc.add_table(rows=1 + len(rows), cols=3)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
t.autofit = False
for col, w in zip(t.columns, COL_W):
    for cell in col.cells:
        cell.width = w

# header
for j, h in enumerate(("Cohort", "Functional group", "SMARTS pattern")):
    fill(t.rows[0].cells[j], h, bold=True, size=9)
    shade(t.rows[0].cells[j], HEADER_FILL)

# body
r = 1
cohort_spans = []  # (start_row, end_row, label)
for cohort, members in COHORTS:
    start = r
    for fg, name in members:
        smarts = "—" if fg is None else FG_DICT[fg][1]
        fill(t.rows[r].cells[0], cohort if r == start else "", bold=True, size=9)
        fill(t.rows[r].cells[1], name, size=9)
        fill(t.rows[r].cells[2], smarts, font=MONO_FONT, size=8)
        r += 1
    cohort_spans.append((start, r - 1, cohort))

# merge cohort cells per cohort block
for start, end, _ in cohort_spans:
    if end > start:
        t.cell(start, 0).merge(t.cell(end, 0))
        vcenter(t.cell(start, 0))

doc.save(OUT)
print(f"rulebook: {RULEBOOK_VERSION}")
print(f"rows: {len(rows)} | Saved: {OUT}")
