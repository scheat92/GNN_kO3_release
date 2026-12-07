from pathlib import Path
import re
import numpy as np
import pandas as pd
import frozen_panels as p
def audit():
    db=pd.read_csv(p.F/'final_DB.csv');ledger=pd.read_csv(p.R/'ledger_kinetic_references.csv').iloc[:,0].fillna('').str.lower()
    ext,_=p.inputs();raw=pd.read_csv(p.R/'curation_ledger.csv');wang=pd.read_csv(p.F.parent/'JHM_CEJ_DB_expansion/wang477_crosswalk.csv')
    studies={'Pryor':('10.1021/ja00335a038',12),'Rath':('10.1016/j.watres.2025.124649',48),'Hopkins':('10.1016/j.jhazmat.2017.05.016',None),'Tay':('10.1016/j.chemosphere.2010.09.004',None)}
    rows=[]
    for name,(doi,num) in studies.items():
        matched=db.kinetic_doi.fillna('').str.lower().str.contains(doi,regex=False)
        if num:matched|=db.original_ref_ids.fillna('').str.contains(r'\['+str(num)+r'\]',regex=True)
        source=ledger.str.contains(doi,regex=False)
        if num:source|=ledger.str.startswith('['+str(num)+']')
        for row in ext[ext.study==name].drop_duplicates('parent_id').itertuples():
            rows.append(dict(study=name,doi=doi,compound=row.compound,parent=row.parent_id,in_raw432=row.parent_id in set(raw.parent_id),in_training=row.parent_id in set(db.parent_id),in_Wang=row.parent_id in set(wang.parent_id),source_in_mapped_ledger=source.any(),training_records_mapped_to_source=matched.sum()))
    out=pd.DataFrame(rows)
    assert len(out)==11 and not out.in_training.any() and not out.in_raw432.any()
    out.to_csv(p.R/'external_overlap_audit.csv',index=False)
if __name__=='__main__':audit()

