from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from rdkit import Chem
import frozen_panels as panels
T=panels.T
R=panels.R
BaseGINE=T.ParentGINE
base_scale=T.scale_graph
PATTERNS = {
    "neutral_nonamide_amine": "[N;X3;+0;!$(N-[C,S,P]=[O,S,N]);!$(N-[O,N,S]);!$(N~[!#6;!#1])]",
    "amide_n": "[#7]-[C;X3](=O)",
    "carboxylate": "[CX3](=O)[O-]",
    "phenolate": "[c]-[O-]",
    "phenolic_oh": "[c]-[O;H1;+0]",
    "conjugated_alkene_carbonyl": "[C;!a]=[C;!a]-[C;X3](=O)",
    "conjugated_alkene_nitrile": "[C;!a]=[C;!a]-C#N",
    "ring_n_s_bond": "[#7;R]~[#16;R]",
}
QUERIES = {name: Chem.MolFromSmarts(value) for name,value in PATTERNS.items()}
EXTRA = ["formal_charge", *QUERIES]
def descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    hits = [len({match[0] for match in mol.GetSubstructMatches(query)}) for query in QUERIES.values()]
    return np.asarray([Chem.GetFormalCharge(mol), *hits], dtype=np.float32)

class ExpandedGINE(BaseGINE):
    def __init__(self, name):
        super().__init__(name)
        if name not in ("GINE_chem18","GINE_zero18"):
            return
        # Start from the same nine-descriptor network, including its RNG state.
        old = self.fc1
        with torch.random.fork_rng(devices=[]):
            self.fc1 = nn.Linear(old.in_features+len(EXTRA), old.out_features)
        with torch.no_grad():
            self.fc1.weight.zero_()
            self.fc1.weight[:, :old.in_features].copy_(old.weight)
            self.fc1.bias.copy_(old.bias)

def mask_extra(graph, scaler, model_name):
    scaled = base_scale(graph, scaler, model_name)
    if model_name == "GINE_zero18":
        scaled.tabular[:, 9:] = 0
    return scaled

def fit(fold):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from rdkit.Chem import rdFingerprintGenerator
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    frame=T.read_manifest(R/'split_manifest.csv');raw=T.load_raw_graphs(frame)
    ext,gs=panels.inputs()
    def widen(g,s):
        z=g.clone();z.tabular=torch.cat((z.tabular,torch.from_numpy(descriptors(s)).view(1,-1)),dim=1);return z
    w={r.row_id:widen(raw[r.row_id],r.smiles) for r in frame.itertuples()};we=[widen(g,s) for g,s in zip(gs,ext.smiles)]
    tr=frame[frame.outer_fold!=fold];te=frame[frame.outer_fold==fold]
    folder=R/'fold_artifacts'/f'fold_{fold}';budget=int(pd.read_csv(folder/'epoch_selection.csv').query("selected and model=='GINE_full'").epochs.item())
    out=[];external=[]
    def save(y,x,name,seed):
        out.append(te.assign(model=name,seed=seed,predicted=y)[['row_id','parent_id','outer_fold','logk','model','seed','predicted']])
        external.append(ext.assign(model=name,fold=fold,seed=seed,log_rate=x))
    T.ParentGINE=ExpandedGINE;T.scale_graph=mask_extra
    for name in ('GINE_chem18','GINE_zero18'):
        for seed in T.SEEDS:
            y,state=T.run_fit(w,tr.row_id.to_numpy(),te.row_id.to_numpy(),name,seed,budget,False)
            net=ExpandedGINE(name);net.load_state_dict(state['weights']);net.eval()
            with torch.inference_mode():v=T.forward_batch(net,T.Batch.from_data_list([mask_extra(g,state['scaler'],name) for g in we])).numpy()
            save(y,v,name,seed)
    T.ParentGINE=BaseGINE;T.scale_graph=base_scale
    for name,graphs,gext in [('RF9',raw,gs),('RF18',w,we)]:
        x=lambda ids:np.stack([graphs[i].tabular.numpy().ravel() for i in ids])
        net=RandomForestRegressor(n_estimators=500,max_features=1.0,random_state=17,n_jobs=1).fit(x(tr.row_id),tr.logk)
        save(net.predict(x(te.row_id)),net.predict(np.stack([g.tabular.numpy().ravel() for g in gext])),name,17)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    def joint(g,sm):return np.r_[g.tabular.numpy().ravel(),gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(sm))]
    xx=pd.DataFrame([joint(raw[r.row_id],r.smiles) for r in frame.itertuples()],index=frame.row_id)
    inner=pd.read_csv(folder/'inner_split.csv');itr=inner.query("inner_role=='train'").row_id;iv=inner.query("inner_role=='validation'").row_id
    y=frame.set_index('row_id').logk
    from sklearn.compose import ColumnTransformer
    def ridge(alpha):return make_pipeline(ColumnTransformer([('scale9',StandardScaler(),list(range(9)))],remainder='passthrough'),Ridge(alpha=alpha))
    best=min((np.mean((ridge(alpha).fit(xx.loc[itr],y.loc[itr]).predict(xx.loc[iv])-y.loc[iv])**2),alpha) for alpha in (.01,.1,1,10,100))[1]
    reg=ridge(best).fit(xx.loc[tr.row_id],tr.logk)
    save(reg.predict(xx.loc[te.row_id]),reg.predict(pd.DataFrame([joint(g,s) for g,s in zip(gs,ext.smiles)])),'Ridge_FP9',17)
    return pd.concat(out),pd.concat(external),dict(fold=fold,ridge_alpha=best)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:r=list(pool.map(fit,range(5)))
    oof=pd.concat([x[0] for x in r]);ex=pd.concat([x[1] for x in r])
    oof.to_csv(R/'expanded_oof.csv',index=False);ex.to_csv(R/'expanded_external_species.csv',index=False)
    pd.DataFrame([x[2] for x in r]).to_csv(R/'ridge_settings.csv',index=False);panels.evaluate(ex,'expanded_external_conditions')

