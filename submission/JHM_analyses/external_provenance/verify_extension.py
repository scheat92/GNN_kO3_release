from pathlib import Path
import csv,hashlib,json,sys,math
from collections import Counter
import numpy as np,pandas as pd
f,p=map(Path,sys.argv[1:3]);m=pd.read_csv(f/'results/split_manifest.csv');t=pd.read_csv(f/'final_DB.csv')
assert len(m)==len(t)==413 and m.parent_id.nunique()==335 and t.species_inchikey.nunique()==412 and m.groupby('parent_id').outer_fold.nunique().max()==1
assert hashlib.sha256((f/'final_DB.csv').read_bytes()).hexdigest()=='3ab947fbb974324e238bbae520ce57bdb049086ee6557d41006a47b5e7bf2f7e'
assert hashlib.sha256((f/'results/split_manifest.csv').read_bytes()).hexdigest()=='6476f99f79328608748d0a23608703a0222e908b3707c0dfdd09e10c1213a012'
raw=pd.read_csv(p/'original_432.csv');aud=pd.read_csv(p/'training_audit.csv');assert len(raw)==432 and len(aud)==413 and set(t.record_id)==set(aud.record_id)
assert aud.evidence_level.value_counts().to_dict()=={'B':224,'D':110,'A':73,'X':4,'C':2}
e=pd.DataFrame(json.loads((p/'external_screen.json').read_text(encoding='utf8')));b=e[e.decision=='bank'];pred=pd.read_csv(p/'external_scored.csv')
assert len(b)==219 and b.parent_id.nunique()==205 and not b[['final413','raw432','Wang477','old_external']].any().any()
assert len(pred)==31 and pred.parent_id.nunique()==18 and len(b[b.scoring=='bank only'])==188
pair=pred.merge(b,on=['study','compound','pH'],suffixes=('','_bank'),validate='one_to_one');np.testing.assert_allclose(pair.observed,pair.observed_bank)
assert set(pred.parent_id).isdisjoint(set(m.parent_id))
ad=pd.read_csv(p/'external_AD_folds.csv');assert len(ad)==95 and len(ad[['compound','state']].drop_duplicates())==19 and not ad[ad.compound.isin(pred.loc[pred.log_error.abs()>2,'compound'])].q3_flag.any()
frozen=pd.read_csv(p/'expected_external_scored.csv');ref=pred.merge(frozen,on=['study','compound','pH'],suffixes=('','_saved'),validate='one_to_one');np.testing.assert_allclose(ref.predicted,ref.predicted_saved,rtol=2e-5);np.testing.assert_allclose(np.log10(pred.predicted/pred.observed),pred.log_error)
print('PASS. 413 records / 335 parents; 219 new measurements / 205 parents; 31 replayed conditions; 95 AD scores.')

