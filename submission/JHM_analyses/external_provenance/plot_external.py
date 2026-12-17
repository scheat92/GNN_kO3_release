"""Plot study-specific signed external errors from the frozen full GINE."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
data=pd.read_csv(p/'external_scored.csv');fig,axes=plt.subplots(1,2,figsize=(10.2,5.6),gridspec_kw={'width_ratios':[1.5,1]},layout='constrained')
a,b=axes
med=data[data.study=='Meyer'].sort_values('log_error').reset_index(drop=True)
a.hlines(med.index,0,med.log_error,colors='#c0cecf',linewidth=1.6)
a.scatter(med.log_error,med.index,c=['#ad552e' if abs(x)>2 else '#236579' for x in med.log_error],s=37,zorder=3)
a.axvline(0,color='#3d4b50',lw=.8);a.axvline(-2,color='#888',ls=':',lw=1);a.axvline(2,color='#888',ls=':',lw=1)
a.set_yticks(med.index,med.compound,fontsize=8.5);a.set_xlabel('Signed error, log₁₀(predicted / measured)');a.set_title('Pharmaceuticals and metabolites, pH 7',loc='left',fontsize=11,weight='bold');a.grid(axis='x',alpha=.15)
colors={'thiamethoxam':'#207489','imidacloprid':'#ad552e','clothianidin':'#406c40'}
for n,r in data[data.study=='Real'].groupby('compound'):
 r=r.sort_values('pH');b.plot(r.pH,r.log_error,'o-',color=colors[n],label=n.capitalize(),lw=1.5,ms=5)
v=data[data.study=='Sales-Alba'].iloc[0];b.scatter([v.pH],[v.log_error],facecolors='white',edgecolors='#202d28',marker='D',s=44,label='Clothianidin, repeat',zorder=4)
b.axhline(0,color='#555',lw=.8);b.set_xticks(range(5,10));b.set_xlabel('Experimental pH');b.set_ylabel('Signed error, log₁₀(predicted / measured)');b.set_title('Neonicotinoids',loc='left',fontsize=11,weight='bold');b.legend(frameon=False,fontsize=8);b.grid(alpha=.15)
for ax in axes:ax.spines[['top','right']].set_visible(False)
for ext in ['png','pdf']:fig.savefig(out/('External_errors_31.'+ext),dpi=300,bbox_inches='tight')

