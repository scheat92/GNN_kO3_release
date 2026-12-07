"""Reproduce held-out mask sensitivities and compare matched fits at the parent level."""
import hashlib
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_parent_gine import (GNN_MODELS, SEEDS, load_raw_graphs, scale_graph,
                                  load_checkpoint, read_manifest)
from recovery_support import recovered_assets
from project_paths import DATASET2_V3_ASSET_MANIFEST_XLSX, DATASET2_V3_SDF_DIR
from alkene_mask import atom_pairs, masked
import pandas as pd
import numpy as np
import torch
import argparse


def paired_control_contrasts(values):
    """Subtract the matched-control shift from the alkene shift in the same records."""
    per_fragment = (values.groupby(["mask", "parent_id", "row_id", "fragment", "i", "j", "model"])
                    .delta.mean())
    records = per_fragment.groupby(level=["mask", "parent_id", "row_id", "fragment", "model"]).mean()
    models = records.unstack("model")
    shifts = (models["GINE_no_CC"] - models["GINE_full"]).unstack("fragment")
    # An alkene may have no non-alkene bond available in that molecule.
    paired = shifts.dropna(subset=["alkene", "control"]).copy()
    paired["difference"] = paired["alkene"] - paired["control"]
    parents = paired.groupby(level=["mask", "parent_id"]).mean()
    results = []
    for mask, frame in parents.groupby(level="mask"):
        rng = np.random.default_rng(5281)
        diff = frame["difference"].to_numpy()
        idx = rng.integers(0, len(diff), size=(10000, len(diff)))
        lo, hi = np.quantile(diff[idx].mean(axis=1), [.025, .975])
        results.append({"mask": mask, "parents": len(frame), "records": len(paired.loc[mask]),
                        "mean_alkene_shift": frame.alkene.mean(), "mean_control_shift": frame.control.mean(),
                        "difference": diff.mean(), "ci_low": lo, "ci_high": hi,
                        "bootstrap_draws": len(idx)})
    return pd.DataFrame(results)


@torch.inference_mode()
def score(results, split_column, output):
    manifest_path = results/"split_manifest.csv"
    frame = read_manifest(manifest_path, split_column)
    expected_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    oof = pd.read_csv(output/"oof_predictions.csv")
    raw = load_raw_graphs(frame)
    assets = pd.read_excel(DATASET2_V3_ASSET_MANIFEST_XLSX).set_index("SMILES", verify_integrity=True)
    paths = {int(p.stem.rsplit("_",1)[1]): p for p in DATASET2_V3_SDF_DIR.glob("*.sdf")}
    assets = recovered_assets(assets, paths)
    def sdf(row):
        if row.record_id.startswith("release-"):
            return paths[int(assets.at[row.smiles,"DatasetIdx"])]
        for base in [results.parent,results.parent.parent/"JHM_CEJ_DB_expansion"]:
            candidate=base/"added_features"/(row.record_id+".sdf")
            if candidate.is_file():return candidate
        raise FileNotFoundError(row.record_id)
    pairs = {r.row_id: atom_pairs(sdf(r), raw[r.row_id], r.row_id)
             for r in frame.itertuples()}
    rows = []
    for fold, held in frame.groupby("outer_fold"):
        for variant in GNN_MODELS:
            expected = oof[(oof.model == variant) & (oof.outer_fold == fold)].set_index("row_id")
            preds = {}
            for seed in SEEDS:
                path = output/"fold_artifacts"/f"fold_{fold}"/f"{variant}_s{seed}.pt"
                state = torch.load(path, map_location="cpu", weights_only=True)
                test_ids = set(held.row_id)
                train_parents = set(frame[frame.row_id.isin(state["train_ids"])].parent_id)
                if (state["manifest_sha256"] != expected_hash or state["split_column"] != split_column or
                    state["outer_fold"] != fold or set(state["train_ids"]) != set(frame.row_id) - test_ids or
                    set(state["test_ids"]) != test_ids or train_parents & set(held.parent_id)):
                    raise ValueError("Checkpoint does not hold out all test parents")
                net, scaler, name = load_checkpoint(path)
                assert name == variant and state["seed"] == seed
                for r in held.itertuples():
                    if not pairs[r.row_id]:
                        continue
                    graph = scale_graph(raw[r.row_id], scaler, variant)
                    batch = torch.zeros(graph.num_nodes,dtype=torch.long)
                    intact = net(graph.x,graph.edge_index,graph.edge_attr,batch,graph.tabular).item()
                    if not np.isclose(masked(net,graph,(),"all_incident"),intact,atol=2e-5):
                        raise ValueError("Empty mask must reproduce the intact graph")
                    preds.setdefault(r.row_id,[]).append(intact)
                    for kind, (i,j) in pairs[r.row_id]:
                        for rule in ("all_incident","internal_only"):
                            changed = masked(net,graph,(i,j),rule)
                            rows.append(dict(row_id=r.row_id, parent_id=r.parent_id, outer_fold=fold,
                                             seed=seed, model=variant, fragment=kind, i=i,j=j,
                                             mask=rule, intact=intact, masked=changed, delta=intact-changed))
            if any(not np.isclose(np.mean(v),expected.at[i,"predicted"],rtol=0,atol=2e-5) for i,v in preds.items()):
                raise ValueError("Checkpoint predictions disagree with recorded OOF predictions")
    values = pd.DataFrame(rows)
    values.to_csv(output/"heldout_mask_predictions.csv",index=False)
    parent = (values.groupby(["mask","fragment","parent_id","row_id","i","j","model"]).delta.mean()
              .groupby(level=["mask","fragment","parent_id","row_id","model"]).mean()
              .groupby(level=["mask","fragment","parent_id","model"]).mean().unstack("model").reset_index())
    parent.to_csv(output/"mask_parent_means.csv",index=False)
    out = []
    for (mask,fragment), part in parent.groupby(["mask","fragment"]):
        rng = np.random.default_rng(5281)
        idx = rng.integers(0,len(part),size=(10000,len(part)))
        for a,b in [("GINE_no_CC","GINE_full"),("GINE_full","GINE_graph")]:
            delta = (part[a]-part[b]).to_numpy()
            ci = np.quantile(delta[idx].mean(axis=1),[.025,.975])
            out.append(dict(mask=mask,fragment=fragment,a=a,b=b,parents=len(part),mean_a=part[a].mean(),
                            mean_b=part[b].mean(),difference=delta.mean(),ci_low=ci[0],ci_high=ci[1]))
    result = pd.DataFrame(out)
    result.to_csv(output/"mask_contrasts.csv",index=False)
    paired_control_contrasts(values).to_csv(output/"mask_paired_alkene_control.csv",index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    base=ROOT.parent/"results"
    score(base, "outer_fold", base)

