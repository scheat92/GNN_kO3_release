"""Summarize direct, parent-held OOF predictions for applicability and species contrasts."""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as std


ROOT = Path(__file__).resolve().parent.parent / "results"
MODELS = ["GINE_graph", "GINE_full", "GINE_no_CC", "RF_ECFP4", "RF_descriptors", "training_mean"]
METRICS = ["R2", "RMSE", "MAE"]
BOOTSTRAPS = 5000
SEED = 20261204
STATE_SUFFIX = re.compile(r"\s*\((?:(?:mono|di|tri|tetra)?(?:anion|cation|protonated|deprotonated)|zwitterion|neutral)\)\s*$", re.I)


def scores(observed, predicted):
    residual = observed - predicted
    return {"R2": 1.0 - np.sum(residual**2) / np.sum((observed - observed.mean())**2),
            "RMSE": np.sqrt(np.mean(residual**2)), "MAE": np.mean(np.abs(residual))}


def read_inputs(root):
    release = pd.read_csv(root / "split_manifest.csv").set_index("row_id").sort_index()
    long = pd.read_csv(root / "oof_predictions.csv")
    if (long.duplicated(["model", "row_id"]).any() or set(long.model) != set(MODELS) or
        not np.allclose(long.logk, long.row_id.map(release.logk), atol=1e-7) or
        not long.parent_id.eq(long.row_id.map(release.parent_id)).all() or
        not long.outer_fold.eq(long.row_id.map(release.outer_fold)).all()):
        raise ValueError("OOF rows, groups, folds or target values disagree with the locked manifest.")
    preds = long.pivot(index="row_id", columns="model", values="predicted").reindex(index=release.index, columns=MODELS)
    if len(long) != len(release) * len(MODELS) or not np.isfinite(preds).all().all():
        raise ValueError("Every model must have one finite held-out prediction per retained row.")
    return release, preds


def applicability(release, preds):
    bins = pd.cut(release.parent_nearest_train_tanimoto, [0, .30, .50, np.inf],
                  right=False, labels=["<0.30", "0.30 to <0.50", ">=0.50"])
    rows = []
    for group, frame in release.groupby(bins, observed=True):
        for model in MODELS:
            rows.append({"similarity_bin": str(group), "model": model, "rows": len(frame),
                         "parents": frame.parent_id.nunique(), **scores(frame.logk, preds.loc[frame.index, model])})
    return pd.DataFrame(rows)


def parent_bootstrap_scores(release, preds, rng):
    """Return paired bootstrap scores and point estimates on one set of held-out records."""
    group, levels = pd.factorize(release.parent_id, sort=True)
    y = release.logk.to_numpy()
    residual = y[:, None] - preds.to_numpy()
    group_rows = np.bincount(group)
    group_y = np.bincount(group, weights=y)
    group_y2 = np.bincount(group, weights=y*y)
    sq = np.stack([np.bincount(group, weights=err**2) for err in residual.T], axis=1)
    ab = np.stack([np.bincount(group, weights=np.abs(err)) for err in residual.T], axis=1)
    # Each draw samples as many parent IDs as there are original parent groups.
    weight = rng.multinomial(len(levels), np.full(len(levels), 1.0/len(levels)), size=BOOTSTRAPS)
    count = weight @ group_rows
    total = weight @ group_y2 - (weight @ group_y)**2 / count
    errors = weight @ sq
    boot = np.stack([1 - errors / total[:, None], np.sqrt(errors / count[:, None]),
                     (weight @ ab) / count[:, None]], axis=-1)
    observed = np.asarray([[scores(y, preds[m].to_numpy())[s] for s in METRICS] for m in MODELS])
    return boot, observed


def interval_table(boot, observed):
    records = []
    def collect(label, draws, point):
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        for j, metric in enumerate(METRICS):
            records.append(dict(comparison=label, metric=metric, point=point[j], lower_95=lo[j], upper_95=hi[j],
                                bootstrap_draws=BOOTSTRAPS, seed=SEED))
    for j, model in enumerate(MODELS):
        collect(model, boot[:, j], observed[j])
    for comparator in ["GINE_graph", "RF_ECFP4", "RF_descriptors", "GINE_no_CC"]:
        i, j = MODELS.index("GINE_full"), MODELS.index(comparator)
        collect("GINE_full minus " + comparator, boot[:, i] - boot[:, j], observed[i] - observed[j])
    return pd.DataFrame(records)


def conditional_intervals(release, preds):
    """Pooled record metrics, conditional on the fitted OOF predictions."""
    draws, point = parent_bootstrap_scores(release, preds, np.random.default_rng(SEED))
    return interval_table(draws, point)


def fold_mean_evaluation(release, preds):
    """Resample parents within each test fold, then equally average its five metric estimates."""
    rng = np.random.default_rng(SEED)
    fold_points = []
    fold_draws = []
    for _, heldout in release.groupby("outer_fold", sort=True):
        draws, points = parent_bootstrap_scores(heldout, preds.loc[heldout.index], rng)
        fold_draws.append(draws)
        fold_points.append(points)
    if len(fold_points) != 5 or not np.isfinite(fold_draws).all():
        raise ValueError("Expected five test folds with finite parent-cluster bootstrap estimates")
    fold_points = np.stack(fold_points)
    means = fold_points.mean(axis=0)
    sd = fold_points.std(axis=0, ddof=1)
    summary = []
    for i, model in enumerate(MODELS):
        row = {"model": model, "folds": len(fold_points)}
        for j, metric in enumerate(METRICS):
            row[metric + "_mean"] = means[i, j]
            row[metric + "_sd"] = sd[i, j]
        summary.append(row)
    intervals = interval_table(np.mean(fold_draws, axis=0), means)
    return pd.DataFrame(summary), intervals


def species_pairs(release, preds):
    x = release.copy()
    # Match the annotated base name as well as a full (stereo-sensitive) neutralized structure.
    # Requiring one net charge and exactly one explicit+implicit H difference avoids artificial
    # stereoisomer, same-charge tautomer or multistep contrasts.
    x["name_key"] = x.compound.map(lambda s: re.sub(r"\s+", "", STATE_SUFFIX.sub("", s).casefold()))
    mols = x.smiles.map(Chem.MolFromSmiles)
    x["stereo_parent"] = mols.map(lambda m: Chem.MolToInchiKey(std.ChargeParent(m)))
    x["hydrogens"] = mols.map(lambda m: sum(a.GetAtomicNum() == 1 for a in Chem.AddHs(m).GetAtoms()))
    pairs = []
    for (parent, name, _), frame in x.groupby(["parent_id", "name_key", "stereo_parent"]):
        if frame.outer_fold.nunique() != 1:
            raise ValueError("Species assigned to distinct test folds.")
        for charge, high in frame.groupby("formal_charge"):
            low = frame[frame.formal_charge == charge - 1]
            if low.empty:
                continue
            if len(high) != 1 or len(low) != 1:
                raise ValueError(f"More than one representation for a matched charge state: {name}")
            h = high.iloc[0]
            l = low.iloc[0]
            if h.hydrogens - l.hydrogens != 1:
                continue
            rec = {"parent_id": parent, "outer_fold": h.outer_fold, "higher_charge_row": h.name,
                   "lower_charge_row": l.name, "higher_charge_species": h.compound, "lower_charge_species": l.compound,
                   "higher_charge": h.formal_charge, "lower_charge": l.formal_charge, "observed_delta": l.logk - h.logk}
            for model in MODELS:
                rec[model] = preds.loc[l.name, model] - preds.loc[h.name, model]
            pairs.append(rec)
    differences = pd.DataFrame(pairs).sort_values(["higher_charge_row", "lower_charge_row"])
    if differences.empty:
        raise ValueError("No one-proton contrasts")
    reports = []
    for model in MODELS:
        obs, pred = differences.observed_delta, differences[model]
        nonzero = obs.abs() > 1e-12
        correct = (np.sign(obs[nonzero]) == np.sign(pred[nonzero])).sum()
        reports.append({"model": model, "pairs": len(obs), "parent_groups": differences.parent_id.nunique(),
                        **scores(obs, pred), "median_observed_delta": np.median(obs), "median_predicted_delta": np.median(pred),
                        "observed_nonzero": nonzero.sum(), "direction_correct": correct, "direction_fraction": correct / nonzero.sum()})
    return differences, pd.DataFrame(reports)


def draw_pairs(differences, root):
    models = [("GINE_graph", "Graph-only GINE", "#376492"), ("GINE_full", "Multimodal GINE", "#ad553b")]
    extent = np.concatenate([differences.observed_delta.to_numpy()] + [differences[m].to_numpy() for m, _, _ in models])
    lo, hi = np.floor(extent.min() - .15), np.ceil(extent.max() + .15)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.right":False, "axes.spines.top":False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, (model, label, color) in zip(axes, models):
        ax.plot([lo, hi], [lo, hi], color="#636363", lw=1.0, ls="--", zorder=1)
        ax.axhline(0, color="#c4c4c4", lw=.7, zorder=1)
        ax.axvline(0, color="#c4c4c4", lw=.7, zorder=1)
        ax.scatter(differences.observed_delta, differences[model], s=21, c=color, edgecolors="white",
                   linewidths=.35, alpha=.85, zorder=2)
        ax.set(xlim=(lo,hi), ylim=(lo,hi), aspect="equal", title=label, xlabel="Observed Δlog₁₀ k")
    axes[0].set_ylabel("Predicted Δlog₁₀ k")
    fig.savefig(root / "Fig_S1_species_contrasts.png", dpi=360, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    release, preds = read_inputs(args.results_dir)
    summary, fold_intervals = fold_mean_evaluation(release, preds)
    summary.to_csv(args.results_dir / "mean_fold_metrics.csv", index=False)
    fold_intervals.to_csv(args.results_dir / "mean_fold_parent_bootstrap_intervals.csv", index=False)
    domain = applicability(release, preds)
    intervals = conditional_intervals(release, preds)
    differences, stats = species_pairs(release, preds)
    domain.to_csv(args.results_dir / "applicability_by_similarity.csv", index=False)
    intervals.to_csv(args.results_dir / "parent_bootstrap_intervals.csv", index=False)
    contrast_intervals = conditional_intervals(
        differences.rename(columns={"observed_delta": "logk"}), differences[MODELS]
    )
    contrast_intervals.to_csv(args.results_dir / "species_contrast_intervals.csv", index=False)
    differences.to_csv(args.results_dir / "species_contrasts.csv", index=False)
    stats.to_csv(args.results_dir / "species_contrast_metrics.csv", index=False)
    draw_pairs(differences, args.results_dir)
    print(summary.to_string(index=False))
    print(fold_intervals[fold_intervals.comparison == "GINE_full minus GINE_graph"].to_string(index=False))
    print(stats.to_string(index=False))
    print(intervals[intervals.comparison == "GINE_full minus GINE_graph"].to_string(index=False))
    print(domain[domain.model == "GINE_full"].to_string(index=False))


if __name__ == "__main__":
    main()

