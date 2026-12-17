"""Publication figures from the archived predictions and the authors' original SVG."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil
F=Path(sys.argv[1]).resolve(); O=Path(sys.argv[2]).resolve()
H=Path(__file__).resolve().parent; R=F/'results'
O.mkdir(exist_ok=True,parents=True)
def treatment():
    c=pd.read_csv(R/'frozen_external_conditions.csv').query("model=='GINE_full'")
    fig,axs=plt.subplots(1,2,figsize=(9.1,3.65),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
    ax=axs[0];pal=['#005a78','#a45812','#437a47','#794979']
    for j,(name,g) in enumerate(c[c.study=='Tay'].groupby('compound',sort=True)):
        g=g.sort_values('pH');ax.plot(g.pH,g.ratio,marker=['o','s','^','D'][j],ms=5.5,ls=['-','--','-.',':'][j],color=pal[j],label=name)
    ax.axhline(1,lw=1,color='.35');ax.set_yscale('log');ax.set(xticks=[2,6,12],xlabel='pH',ylabel='Predicted / observed apparent rate',title='A   Paraben rate errors')
    ax.legend(frameon=False,fontsize=8,ncol=2)
    ax=axs[1];v=c.query("study=='Rath' and pH==7").sort_values('compound')
    x=np.arange(len(v))
    for shift,col,label,color in [(-.18,'observed','Measured rate','#366975'),(.18,'predicted','Predicted rate','#c78049')]:
        val=-100*np.expm1(-.001*v[col].to_numpy())
        ax.bar(x+shift,val,.34,label=label,color=color)
        for i,y in enumerate(val):ax.text(i+shift,y+1.3,f'{y:.1f}%',ha='center',fontsize=8)
    ax.set(xticks=x,xticklabels=v.compound,ylim=(0,110),xlabel='Biocide at pH 7',ylabel='Calculated direct ozone loss (%)',title='B   Effect at fixed ozone exposure')
    ax.legend(loc='center left',bbox_to_anchor=(-.015,.6),frameon=False,fontsize=8)
    for ax in axs:ax.spines[['top','right']].set_visible(False)
    fig.savefig(O/'Figure_5_external.png',dpi=500,facecolor='white');fig.savefig(O/'Figure_5_external.pdf',facecolor='white');plt.close(fig)
def update_author_svg():
    ET.register_namespace('','http://www.w3.org/2000/svg')
    tree=ET.parse(H/'author_graphical_abstract.svg'); group=list(tree.getroot())[0]
    means=pd.read_csv(R/'mean_fold_metrics.csv').set_index('model').R2_mean
    masks=pd.read_csv(R/'mask_parent_means.csv').query("mask=='all_incident' and fragment=='alkene'")
    db=pd.read_csv(F/'final_DB.csv')
    changes={1:f'{len(db)} kinetic records',115:f'{db.parent_id.nunique()} parent compounds',
        54:f'R² = {means.GINE_graph:.3f}',85:f'R² = {means.GINE_full:.3f}',121:f'{abs(db.logk.min()):.1f} to {db.logk.max():.1f}',
        98:'Disable count and refit with paired seeds',129:'Mean prediction change (Δ log k'}
    def xloc(e,x):
        parts=e.get('transform').split();parts[4]=str(round(x,2));e.set('transform',' '.join(parts))
    for rect,label,key in [(88,89,'GINE_graph'),(91,92,'GINE_full'),(94,95,'GINE_no_CC')]:
        val=masks[key].mean();width=128.5*val;group[rect].set('width',f'{width:.4f}');changes[label]=f'{val:.2f}';xloc(group[label],1414+width+11)
    for i,text in changes.items():group[i].text=text
    xloc(group[130],1476);xloc(group[131],1499)
    tree.write(O/'Graphical_Abstract.svg',encoding='utf-8',xml_declaration=True)
    # SVG review overlay, generated only by highlighting updated data labels.
    for i in changes:
        e=group[i];e.set('style','paint-order:stroke;stroke:#ffeb3b;stroke-width:7;stroke-linejoin:round')
    tree.write(O/'Graphical_Abstract_changes.svg',encoding='utf-8',xml_declaration=True)
def primary():
    sys.path.insert(0,str(F))
    import paper_analysis as a
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        # S2 writer reads and writes from RES. Provide an isolated copy of tabular outputs.
        temp=Path(temp)
        for p in R.glob('*.csv'):shutil.copy2(p,temp/p.name)
        f=pd.read_csv(R/'analysis_manifest.csv',index_col='row_id');a.figures.RES=temp;a.figures.BASE=F;a.figures.OUT=O
        a.figures.workflow(f);a.figures.distribution(f.reset_index());a.figures.performance();a.figures.sensitivity()
        a.figures.external_ph();shutil.copy2(temp/'Fig_S2_external_pH.png',O)
        pairs=pd.read_csv(R/'species_contrasts.csv');a.a.draw_pairs(pairs,O)
    import subprocess
    import applicability_domain as ad
    # Render the published S3 panel instructions with the archived split-local diagnostics.
    obs=pd.read_csv(R/'ad_species_fold.csv').query("source=='OOF'").copy()
    obs['error']=obs.predicted-obs.logk
    tr=pd.read_csv(R/'train_fit_predictions.csv').groupby('row_id').agg(logk=('logk','first'),predicted=('predicted','mean'))
    score=pd.read_csv(R/'ad_internal_errors.csv');BINS=ad.BINS;LABELS=ad.LABELS
    with plt.rc_context(rc=plt.rcParamsDefault):
        fig,ax=plt.subplots(1,3,figsize=(12.8,3.8),layout='constrained')
        ax[0].scatter(tr.logk,tr.predicted,s=9,c='#97a8b4',alpha=.48,label='In-training means')
        ax[0].scatter(obs.logk,obs.predicted,s=10,c='#17685f',alpha=.47,label='Held out')
        ax[0].plot([-2.7,10],[-2.7,10],lw=.9,c='#222');ax[0].legend(fontsize=7);ax[0].set(xlabel='Observed log₁₀ k',ylabel='Predicted log₁₀ k',title='A    Prediction')
        ax[1].scatter(obs.predicted,obs.error,s=10,c='#17685f',alpha=.5);ax[1].axhline(0,c='#222',lw=.8);ax[1].set(xlabel='Held-out predicted log₁₀ k',ylabel='Predicted − observed',title='B    Held-out residuals')
        bins=score.query("by=='bin'").set_index('group').loc[LABELS];x=np.arange(len(bins))
        ax[2].bar(x-.18,bins.rmse,.36,label='RMSE',color='#246c73');ax[2].bar(x+.18,bins.mae,.36,label='MAE',color='#cea267')
        ax[2].set_xticks(x,[v+'\nn='+str(n) for v,n in zip(LABELS,bins.n)],fontsize=7);ax[2].set(xlabel='Nearest training-parent Tanimoto',ylabel='Error (log₁₀ k)',title='C    Structural support');ax[2].legend(fontsize=8)
        fig.savefig(O/'Fig_S3_domain.png',dpi=250);plt.close(fig)
    local=H/'local_ad'
    if (local/'make_report.py').exists():
        subprocess.run([sys.executable,str(local/'make_report.py')],check=True)
        shutil.copy2(local/'heldout_AD.png',O/'Fig_S4_local_AD.png')
if __name__=='__main__':
    primary();treatment();update_author_svg()

