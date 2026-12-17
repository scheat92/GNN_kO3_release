"""shap_cohorts.py (unchanged) on the nested-tuned GINE models of refit_save.py.
usage: python run_shap_tuned.py [--jobs 4]      -> ../results/shap/"""
import sys
from pathlib import Path
W = Path(__file__).resolve().parent
sys.path.insert(0, str(W)); sys.path.insert(0, str(W.parents[1] / 'shap_cohorts'))
import shap_cohorts as SH  # noqa: E402
import tuned_models as TM  # noqa: E402
TM.install(SH.SM)
assert SH.T is SH.SM.T
sys.argv = ['shap_cohorts.py', '--out', str(W.parent / 'results' / 'shap')] + sys.argv[1:]
SH.main()
