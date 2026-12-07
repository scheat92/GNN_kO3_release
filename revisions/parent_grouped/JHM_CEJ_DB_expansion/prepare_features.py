"""Generate and independently replay graph/electronic assets using the frozen 389 pipeline."""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"JHM_CEJ_species_recovery/code"
sys.path.insert(0,str(BASE/"revision"))
import external_ph as chemistry

def main(xtb):
    assets=HERE/"added_features"
    assets.mkdir(exist_ok=True)
    rows=pd.read_csv(HERE/"verified_additions.csv")
    records=[]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for row in rows.itertuples():
            mol=chemistry.structure(row.smiles,folder/"prepared.sdf")
            (assets/(row.record_id+".sdf")).write_bytes((folder/"prepared.sdf").read_bytes())
            xyz=chemistry.xyz_from_smiles(row.smiles,folder).splitlines()
            xyz[1]=row.record_id
            geometry="\n".join(xyz)+"\n"
            homo,fukui=chemistry.quantum(xtb,geometry,row.smiles)
            assert Chem.GetFormalCharge(mol)==row.formal_charge and len(fukui)==mol.GetNumHeavyAtoms()
            assert np.isfinite(homo) and np.isfinite(fukui).all()
            records.append(dict(record_id=row.record_id,smiles=row.smiles,xyz=geometry,formal_charge=row.formal_charge,
                                homo_eV=homo,fukui_minus_heavy=fukui.tolist()))
    f=assets/"quantum.json"; f.write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
    qc=[]
    for r in json.loads(f.read_text(encoding="utf-8")):
        h,v=chemistry.quantum(xtb,r["xyz"],r["smiles"])
        dh=abs(h-r["homo_eV"]);dv=np.max(np.abs(v-np.asarray(r["fukui_minus_heavy"])))
        assert dh<=0.001 and dv<=0.0001
        qc.append(dict(record_id=r["record_id"],absolute_HOMO_replay_error_eV=dh,max_absolute_Fukui_replay_error=dv))
    pd.DataFrame(qc).to_csv(assets/"replay.csv",index=False)
    print("Verified",len(qc),"electronic inputs from saved geometries.")
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("xtb",type=Path)
    main(parser.parse_args().xtb.resolve())
