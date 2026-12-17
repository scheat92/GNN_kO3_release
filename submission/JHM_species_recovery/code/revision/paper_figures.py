"""Generate the four main figures and the vector graphical abstract from the locked analysis."""
from pathlib import Path
import sys
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.fg_profiler import profile_smiles
from rdkit import Chem
from rdkit.Chem import AllChem
BASE = ROOT.parent
RES, OUT = BASE/"results", BASE/"figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"svg.fonttype":"none","axes.labelcolor":"#203644"})
BLUE,TEAL,ORANGE,GREY = "#215788","#117F76","#B85A28","#617280"
NAMES = {"GINE_full":"GINE + descriptors","GINE_graph":"Graph-only GINE","GINE_no_CC":"GINE, C=C count ablated",
         "RF_ECFP4":"Fingerprint RF","RF_descriptors":"Descriptor RF","training_mean":"Training mean"}


def save(fig, name):
    fig.savefig(OUT/(name+".png"),dpi=340,facecolor="white",bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def workflow(f):
    fig, ax = plt.subplots(figsize=(8.3,4.35)); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=0.018",
                                   facecolor=color,edgecolor="#99ACB7",lw=.8))
        ax.text(x+.018,y+h-.045,title,weight="bold",fontsize=11,va="top",color="#142E40")
        ax.text(x+.018,y+h-.125,body,va="top",fontsize=8.8,linespacing=1.40,color="#253C49")
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",color="#566E7C",mutation_scale=12))
    box(.025,.58,.28,.34,"Species records",f"{len(f)} curated records\n{f.parent_id.nunique()} parent groups\nIonization states retained","#EAF2F6")
    box(.366,.58,.27,.34,"Outer assessment","Five folds by parent\nAll states stay together\nEach record held out once","#EAF2F6")
    box(.695,.58,.28,.34,"GINE training","Group-disjoint validation\nChoose 80 or 160 epochs\nRefit on outer training set","#EAF2F6")
    arrow(.311,.75,.358,.75);arrow(.644,.75,.687,.75)
    box(.13,.08,.335,.33,"Held-out prediction","Raw log-rate predictions\nGINE and forest baselines\nParent bootstrap for contrasts","#EEF6F2")
    box(.53,.08,.335,.33,"Held-out masking","Intact vs. masked predictions\nPaired seeds and settings\nTest both mask definitions","#EEF6F2")
    arrow(.80,.57,.38,.42);arrow(.84,.57,.73,.42)
    save(fig,"Figure_1_workflow")


def distribution(f):
    spec=importlib.util.spec_from_file_location("cohort_module",ROOT/"explain/GINE_ImplicitH_Kekule_Multi_v4/reclassify_fg_cohorts_GINE_ImplicitH_Kekule_Multi_v4.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    frame=f.copy()
    frame["cohort"]=[module.get_fg_class(profile_smiles(s)["detected_fg_ids"]) for s in f.smiles]
    frame["cohort"]=frame.cohort.replace({"Phenol + Arylamine":"Others"})
    frame[["row_id","cohort","logk"]].to_csv(RES/"cohort_distribution.csv",index=False)
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.6),gridspec_kw={"width_ratios":[1,2]},layout="constrained")
    a.hist(f.logk,bins=np.arange(-2.5,11,.5),color=BLUE,edgecolor="white",lw=.5)
    a.set(xlabel="Observed log₁₀ k",ylabel="Records");a.set_title("(a)  All records",loc="left",weight="bold")
    groups=list(frame.groupby("cohort"));groups.sort(key=lambda g:g[1].logk.median(),reverse=True)
    rng=np.random.default_rng(47)
    for j,(name,g) in enumerate(groups):
        y=g.logk.to_numpy()
        b.plot(rng.uniform(j-.17,j+.17,len(y)),y,".",alpha=.42,ms=3.5,color=BLUE)
        b.plot([j-.23,j+.23],[np.median(y)]*2,color="#0C2C36",lw=2)
    b.set_xticks(range(len(groups)),[k.replace("Phenol/Phenoxide","Phenol/phenoxide")+f" ({len(v)})" for k,v in groups],
                 rotation=38,ha="right")
    b.set(ylabel="Observed log₁₀ k");b.set_title("(b)  Functional-group cohorts",loc="left",weight="bold")
    save(fig,"Figure_2_distribution")


def performance():
    pred = pd.read_csv(RES/"oof_predictions.csv")
    folds = pd.read_csv(RES/"fold_metrics.csv")
    keys = ["GINE_full", "GINE_no_CC", "GINE_graph", "RF_descriptors", "RF_ECFP4", "training_mean"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.65),
                               gridspec_kw={"width_ratios": [1, 1.17]}, layout="constrained")
    for model, color, marker in [("GINE_graph", ORANGE, "o"), ("GINE_full", BLUE, ".")]:
        records = pred[pred.model == model]
        a.scatter(records.logk, records.predicted, s=10, alpha=.45, color=color,
                  marker=marker, label=NAMES[model], linewidths=0)
    limits = (min(-2.5, np.floor(pred[["logk","predicted"]].min().min())), max(10.4,np.ceil(pred[["logk","predicted"]].max().max())))
    a.plot(limits, limits, ls="--", lw=.9, color=GREY)
    a.set(xlim=limits, ylim=limits, aspect="equal", xlabel="Observed log₁₀ k",
          ylabel="Held-out predicted log₁₀ k")
    a.legend(loc="upper left", fontsize=8, frameon=False)
    a.set_title("(a)  Parent-held-out predictions", loc="left", weight="bold", fontsize=10)

    colors = [BLUE, TEAL, ORANGE, GREY, GREY, GREY]
    for index, (key, color) in enumerate(zip(keys, colors)):
        values = folds.loc[folds.model.eq(key)].sort_values("outer_fold").R2.to_numpy()
        offsets = np.linspace(-0.13, 0.13, len(values))
        b.scatter(values, index + offsets, marker="o", s=21, facecolors="white",
                  linewidths=0.85, edgecolors=color, alpha=0.9, zorder=2)
        b.scatter(values.mean(), index, marker="D", s=34, color=color, zorder=3)
    b.set_yticks(range(len(keys)), [NAMES[key] for key in keys], fontsize=8.2)
    b.set_ylim(len(keys)-.45, -.6)
    b.set_xlabel("Test-fold R²")
    b.set_title("(b)  Five folds (○) and mean (◆)", loc="left", weight="bold", fontsize=10)
    b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    b.grid(axis="x", color="#DDE5E8", lw=.6)
    save(fig, "Figure_3_evaluation")


def sensitivity():
    means=pd.read_csv(RES/"mask_parent_means.csv")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.65),sharey=True,layout="constrained")
    for a,mask,title in zip(axes,["all_incident","internal_only"],["(a)  All incident bonds","(b)  Internal bond only"]):
        q=means[(means["mask"]==mask)&(means.fragment=="alkene")]
        for _,r in q.iterrows():
            a.plot([0,1,2],[r.GINE_graph,r.GINE_full,r.GINE_no_CC],color=GREY,alpha=.16,lw=.6)
        for j,(key,c) in enumerate([("GINE_graph",ORANGE),("GINE_full",BLUE),("GINE_no_CC",TEAL)]):
            a.scatter(j,q[key].mean(),s=54,color=c,edgecolor="white",linewidth=.8,zorder=3)
        a.axhline(0,ls="--",color=GREY,lw=.8);a.set_xticks([0,1,2],["Graph only","Full","C=C count\nablated"])
        a.set_title(title,loc="left",weight="bold");a.set_xlim(-.35,2.35)
    axes[0].set_ylabel("Intact − masked prediction (log₁₀ units)")
    save(fig,"Figure_4_masking")


def external_ph():
    records = pd.read_csv(RES / "external_ph_validation.csv")
    names = ["N-acetylglycine", "N-acetyl-L-serine"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), layout="constrained", sharey=True)
    for panel, (ax, compound) in enumerate(zip(axes, names)):
        subset = records[records.compound == compound]
        observed = subset[subset.model == "GINE_full"].sort_values("pH")
        grid = np.linspace(observed.pH.min(), observed.pH.max(), 150)
        for model, color, symbol, style in [
            ("GINE_full", BLUE, "Full GINE", "-"),
            ("GINE_graph", ORANGE, "Graph only", "--"),
        ]:
            row = subset[subset.model == model].iloc[0]
            anion = 1 / (1 + 10.0 ** (row.pKa - grid))
            rate = (1 - anion) * 10.0 ** row.predicted_neutral_logk + anion * 10.0 ** row.predicted_anion_logk
            ax.plot(grid, rate, lw=1.85, color=color, ls=style, label=symbol)
        ax.errorbar(observed.pH, observed.published_kapp, yerr=observed.published_plus_minus,
                    fmt="o", capsize=3.2, mfc="white", mec="#1A2934", ms=6, color="#1A2934",
                    lw=1.35, zorder=4, label="Measured")
        ax.set_yscale("log")
        ax.set_xlabel("pH")
        ax.set_title(f"({chr(97+panel)})  {compound}", loc="left", weight="bold", fontsize=10)
        ax.set_xticks(observed.pH, [f"{value:.1f}" for value in observed.pH])
        ax.grid(axis="y", which="major", color="#DFE5E8", lw=.6)
        ax.margins(x=.09, y=.12)
    axes[0].set_ylabel("Apparent rate constant (M⁻¹ s⁻¹)")
    axes[1].legend(frameon=False, fontsize=7.6, loc="best")
    fig.savefig(RES / "Fig_S2_external_pH.png", dpi=340, facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def graphical_abstract(frame):
    scores=pd.read_csv(RES/"fold_metrics.csv").groupby("model")["R2"].mean()
    q=pd.read_csv(RES/"mask_contrasts.csv").query("fragment == 'alkene' and mask == 'all_incident' and a == 'GINE_no_CC'").iloc[0]
    fig=plt.figure(figsize=(10.8,4.28),facecolor="white")
    fig.text(.045,.89,"Predicting aqueous ozone reactivity",size=23,weight="bold",color="#183446")
    fig.text(.045,.795,"Species-resolved kinetics of organic contaminants",size=13.5,color=GREY)
    ax=fig.add_axes([.045,.21,.24,.45]);ax.axis("off")
    mol=Chem.MolFromSmiles("CC=CC");AllChem.Compute2DCoords(mol);pos=mol.GetConformer().GetPositions()
    for bond in mol.GetBonds():
        p=pos[bond.GetBeginAtomIdx(),:2];r=pos[bond.GetEndAtomIdx(),:2]
        v=r-p
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            normal=np.array([-v[1],v[0]])/np.linalg.norm(v)*.075
            for sign in (-1,1):
                a,b=p+sign*normal,r+sign*normal
                ax.plot([a[0],b[0]],[a[1],b[1]],color=TEAL,lw=2.4)
        else:
            ax.plot([p[0],r[0]],[p[1],r[1]],color=BLUE,lw=2.4)
    ax.set_aspect("equal");ax.margins(.2)
    fig.text(.045,.66,f"{len(frame)} kinetic records",size=14,weight="bold",color="#183446")
    fig.text(.045,.135,f"{frame.parent_id.nunique()} parent groups",size=12,color=GREY)
    fig.text(.34,.66,"Unseen parent compounds",size=14,weight="bold",color="#183446")
    for y,key,c in [(.49,"GINE_full",BLUE),(.36,"GINE_graph",ORANGE),(.23,"RF_descriptors",TEAL)]:
        fig.text(.34,y,NAMES[key],size=11.5,color=c);fig.text(.59,y,f"{scores.loc[key]:.2f}",size=12,weight="bold",color=c)
    fig.text(.34,.135,"Mean test-fold R²",size=10.5,color=GREY)
    fig.text(.677,.66,"Alkene graph masking",size=14,weight="bold",color="#183446")
    fig.text(.677,.46,f"{q.difference:+.2f} log₁₀ units",size=20,weight="bold",color=TEAL)
    fig.text(.677,.335,"Change in masking response\nwhen C=C count is ablated",size=11.4,color="#183446",linespacing=1.4)
    fig.text(.677,.135,f"95% parent interval [{q.ci_low:+.2f}, {q.ci_high:+.2f}]",size=10,color=GREY)
    panels = [pd.read_csv(RES / name) for name in
              ("external_ph_validation.csv", "external_biocide_validation.csv", "external_uv_predictions.csv")]
    external = pd.concat([panel[panel.model == "GINE_full"] for panel in panels], ignore_index=True)
    over = int((external.log10_error > 0).sum())
    fig.text(.045,.036,f"Full GINE overpredicted {over} of {len(external)} external observations "
                       f"across {external.parent_id.nunique()} new parents.",size=11,color="#183446")
    fig.savefig(BASE/"Graphical_Abstract.svg",format="svg",facecolor="white");fig.savefig(BASE/"Graphical_Abstract.png",dpi=300,facecolor="white");plt.close(fig)


if __name__ == "__main__":
    frame=pd.read_csv(RES/"split_manifest.csv")
    workflow(frame);distribution(frame)
    if "--dataset-only" not in sys.argv:
        performance();sensitivity();graphical_abstract(frame)
        external_ph()

