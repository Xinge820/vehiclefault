"""Two recorded vehicles with the same assigned age, no exposed identifiers in figure."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'plan_ledger.csv',index_col='vehicle_id')
ds=d.loc[[237,5040]]
assert ds.age.eq(139.6).all() and ds.event.tolist()==[1,0]
fig,ax=plt.subplots(figsize=(10.8,4.6))
ax.set_xlim(82,224)
ax.set_ylim(-.9,3.25)
ax.axis('off')
ink='#163450'; sea='#13796d'; orange='#b95428'; slate='#516475'
ax.text(82,3.03,'One scheduled inspection, two follow-up outcomes',weight='bold',color=ink,fontsize=16)
ax.text(82,2.69,'Scania Component X    /    Two validation vehicles at the same operating age',color=slate,fontsize=10.6)
ax.plot([139.6,139.6],[-.15,2.03],ls='--',lw=1.4,color=ink)
ax.text(139.6,2.18,'Prediction at 139.6',ha='center',weight='bold',color=ink,fontsize=11)
for (_,row),y,case in zip(ds.iterrows(),[1.50,.28],['A','B']):
    age=row.age
    last=row['last']
    col=orange if row.event else slate
    ax.text(82,y,case,color=ink,fontsize=13,va='center',weight='bold')
    ax.plot([89,last],[y,y],color=sea,lw=4,solid_capstyle='round')
    ax.plot([last,age],[y,y],color='#8c9fa9',lw=1.3)
    ax.scatter(last,y,s=55,c=sea,edgecolors='white',zorder=3)
    ax.text(89,y+.2,f'Last reading   {last:g}',color=sea,fontsize=10.7)
    ax.text(89,y-.3,f'{int(min(row.n,32))} of {int(row.n)} rows in window',color=slate,fontsize=9.8)
    ax.plot([age,row.Y],[y,y],color=col,lw=2.2)
    ax.scatter(row.Y,y,marker='D' if row.event else '|',s=76 if row.event else 165,c=col,zorder=4)
    ax.text(row.Y,y+.2,('Repair   ' if row.event else 'Censored   ')+f'{row.Y:g}',color=col,ha='center',fontsize=10.7)
    ax.text(age+2,y-.31,f'Observed follow-up   {row.U:g}     /     event = {int(row.event)}',color=ink,fontsize=10.2)
ax.text(82,-.6,'Operating time units. Earlier input history is abbreviated. Follow-up begins at the scheduled age, even if the last reading is older.',fontsize=9.15,color=slate)
fig.tight_layout()
for ext in ['pdf','png']:
    fig.savefig(root/('timeline.'+ext),dpi=155,bbox_inches='tight')
