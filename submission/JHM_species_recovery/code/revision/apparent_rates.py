"""Reconstruct apparent direct-ozone rate constants from parent-held-out species predictions."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]/"results"
# Apparent rates (M^-1 s^-1). 4-chlorophenol endpoint rows in the author ledger cite
# Hoigne & Bader (1983); these three comparison points are from Benitez et al. Table 1.
CASES = [
    ("4-chlorophenol", 9.2, {2.0:655., 2.5:1586., 3.0:2437.},
     "10.1016/S0304-3894(00)00269-7", "separate study from the two species labels"),
    ("triclosan", 8.1, {7.0:3.8e7},
     "10.1016/j.watres.2007.02.049", "same source as species labels; illustration"),
]


def main():
    table = pd.read_csv(BASE/"oof_predictions.csv")
    results = []
    for compound, pka, refs, doi, scope in CASES:
        for model in ("GINE_full", "GINE_graph"):
            source = table[table.model == model].set_index(table[table.model == model].compound.str.lower())
            neutral, anion = source.loc[compound],source.loc[compound+" (anion)"]
            assert neutral.parent_id == anion.parent_id and neutral.outer_fold == anion.outer_fold
            for ph in sorted(set(refs).union([6.,7.,8.])):
                alpha = 1/(1+10**(pka-ph))
                def kapp(field):
                    return (1-alpha)*10**neutral[field]+alpha*10**anion[field]
                pred = kapp("predicted")
                reference = refs.get(ph,np.nan)
                results.append(dict(compound=compound,model=model,outer_fold=neutral.outer_fold,
                                    pH=ph,pKa=pka,anion_fraction=alpha,kapp_pred=pred,
                                    kapp_from_observed_species=kapp("logk"),published_kapp=reference,
                                    log10_error=np.log10(pred/reference),kapp_seed17=kapp("predicted_s17"),
                                    kapp_seed53=kapp("predicted_s53"),reference_doi=doi,reference_scope=scope))
    pd.DataFrame(results).to_csv(BASE/"apparent_rate_examples.csv",index=False)


if __name__ == "__main__":
    main()

