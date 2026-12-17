import sys, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W=sys.argv[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(6.2,3.4),dpi=200)
for m,lab,c in [('full','Multi-modal (GINE + descriptors)','#4C72B0'),('graph','Single-modal (graph only)','#DD8452')]:
    d=pd.read_csv(f'{W}/curve_{m}_f0.csv'); ax.plot(d.epoch,d.val_rmse,color=c,lw=1.3,label=lab)
ax.axhline(2.45,color='#888',ls=':',lw=1); ax.text(2950,2.49,'training-mean RMSE ≈ 2.45',ha='right',fontsize=7.5,color='#666')
for e in (80,160): ax.axvline(e,color='#B03A2E',ls='--',lw=.9)
ax.text(165,3.3,'current candidates\n(80, 160)',color='#B03A2E',fontsize=7.5)
ax.set_ylim(1.0,3.6); ax.set_xlim(0,3000); ax.set_xlabel('Epoch'); ax.set_ylabel('Inner-validation RMSE (log k)')
ax.set_title('Outer fold 0, inner parent-grouped split (262 train / 68 val), seed 17, no SWA',fontsize=8)
ax.legend(frameon=False,fontsize=8,loc='upper right',bbox_to_anchor=(1,.9))
fig.tight_layout(); fig.savefig(f'{W}/learning_curve_f0.png')
