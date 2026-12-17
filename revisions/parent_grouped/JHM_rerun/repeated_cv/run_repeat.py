"""Run one repeat of the parent-grouped repeated CV with the released, unmodified training code.

Only two things differ from run_final.py:
  1. outer folds are read from manifests/split_manifest_repeat{R}.csv (record set and features identical);
  2. for R >= 1 the inner GroupShuffleSplit seed is 912 + fold + 1000*R (R = 0 keeps 912 + fold).
usage: python run_repeat.py R OUT_DIR [--jobs N] [--verify-only]
"""
import sys
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parent
F = W.parents[1] / 'JHM_CEJ_final_DB'   # revisions/parent_grouped/JHM_CEJ_final_DB
sys.path.insert(0, str(F))
import run_final  # noqa: E402  (patches the 413-record inputs into the released trainer)
T = run_final.training

R = int(sys.argv[1]); out = Path(sys.argv[2]); rest = sys.argv[3:]
manifest = W / 'manifests' / f'split_manifest_repeat{R}.csv'
FROZEN = F / 'results' / 'split_manifest.csv'


def read_manifest(path, split_column='outer_fold'):
    base = run_final.read_manifest(FROZEN, split_column)          # all DB/endpoint checks
    rep = pd.read_csv(path).set_index('record_id')
    if set(rep.index) != set(base.record_id):
        raise ValueError('Repeat manifest covers a different record set')
    m = base.copy(); m['outer_fold'] = rep.loc[m.record_id, 'outer_fold'].to_numpy()
    if m.groupby('parent_id').outer_fold.nunique().max() != 1 or set(m.outer_fold) != set(range(5)):
        raise ValueError('Invalid repeat folds')
    return m


T.read_manifest = read_manifest
if R > 0:
    _GSS = T.GroupShuffleSplit
    T.GroupShuffleSplit = lambda **kw: _GSS(**{**kw, 'random_state': kw['random_state'] + 1000 * R})

sys.argv = [sys.argv[0], '--manifest', str(manifest), '--output', str(out), '--threads', '1'] + rest
T.main()
