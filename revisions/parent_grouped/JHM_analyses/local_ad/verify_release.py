"""Replay all calculations against the archived submission in a fresh directory."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent
Z=Path(sys.argv[1]).resolve()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

with tempfile.TemporaryDirectory(prefix='ad413_') as folder:
    area=Path(folder).resolve()
    with zipfile.ZipFile(Z) as archive:
        for member in archive.namelist():
            if area not in (area/member).resolve().parents:
                raise ValueError(member)
        archive.extractall(area)
    F=area/'JHM_CEJ_final_DB'
    job=area/'replay'
    job.mkdir()
    for script in ('local_sites.py','evaluate_support.py','evaluate_errors.py'):
        shutil.copyfile(H/script,job/script)
        proc=subprocess.run([sys.executable,str(job/script),str(F)],cwd=job,capture_output=True)
        if proc.returncode:
            raise RuntimeError(script+' failed: '+proc.stderr.decode('utf-8',errors='replace')[-2800:])
    csvs=sorted(p.name for p in job.glob('*.csv'))
    for name in csvs:
        if sha(H/name)!=sha(job/name):
            pd.testing.assert_frame_equal(pd.read_csv(H/name),pd.read_csv(job/name), rtol=1e-12,atol=1e-12)
    with np.load(H/'site_cache.npz') as first,np.load(job/'site_cache.npz') as replay:
        assert set(first)==set(replay)
        for name in first:
            np.testing.assert_allclose(first[name],replay[name],rtol=0,atol=1e-12)
    results={name:sha(F/'results'/name) for name in ['split_manifest.csv','oof_predictions.csv','ad_species_fold.csv','ad_train_reference.csv','frozen_external_conditions.csv','frozen_external_species.csv']}
    audit=dict(release_zip_sha256=sha(Z),database_sha256=sha(F/'final_DB.csv'),results_sha256=results,
      verified_csvs=csvs,site_cache_reproduced=True,replay='Full replay from the submission ZIP in a clean temporary directory.',
      frozen_model='GINE_full, five frozen parent folds, two seeds',n_records=413,n_parents=335,
      n_external_conditions=25,n_external_species=18,n_external_parents=11)
    (H/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print('Clean release replay passed;',len(csvs),'tables and all fingerprint matrices.')

