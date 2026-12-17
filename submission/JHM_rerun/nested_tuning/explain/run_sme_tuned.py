"""sme_cohorts.py (unchanged) on the nested-tuned GINE models of refit_save.py.
usage: python run_sme_tuned.py      -> ../results/sme/"""
import sys
from pathlib import Path
W = Path(__file__).resolve().parent
sys.path.insert(0, str(W)); sys.path.insert(0, str(W.parents[1] / 'sme_cohorts'))
import sme_cohorts as SM  # noqa: E402
import tuned_models as TM  # noqa: E402
TM.install(SM)
sys.argv = ['sme_cohorts.py', '--out', str(W.parent / 'results' / 'sme')]
SM.main()
