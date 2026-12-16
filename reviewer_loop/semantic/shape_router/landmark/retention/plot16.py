"""Plot only committed summary statistics."""
from verify16 import load,np,ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ink,tone,teal,amber,gray='#152E46','#4B6276','#087C76','#AC4F23','#A9BBC8'
    fig,axes=plt.subplots(1,3,figsize=(13,4.9),dpi=145,gridspec_kw={'width_ratios':[.94,1,1.08]})
    fig.subplots_adjust(top=.723,bottom=.27,left=.06,right=.97,wspace=.58)
    fig.text(.031,.906,'What reaches E1, and what actually improves?',color=ink,fontsize=18,weight='bold')
    fig.text(.032,.835,'Scania development vehicles    /    6 seeds    /    3 shifted inspection schedules',color=tone,fontsize=11)
    for ax,title in zip(axes,['A    E1 risk signal','B    E1 & E2 exchange','C    Ranking vs. TimesNet']):
        ax.set_title(title,loc='left',fontsize=12,color=ink,weight='bold',pad=15)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both',length=0,colors=tone,labelsize=9,pad=5)
        ax.set_axisbelow(True)
    a=axes[0]
    probes=load('probes')
    z=probes[(probes.expert==1)&(probes.target=='level')].pivot(index='seed',columns='layer',values='r2')
    z=z[['hidden','trunk','write']]
    a.grid(axis='y',color='#E2EAEF')
    a.plot(z.T.values,color=gray,lw=1,alpha=.85)
    a.plot(z.mean().values,color=teal,lw=2.5,marker='o',ms=6)
    for j,x in enumerate(z.mean().values):
        a.text(j,x+(.0024 if j!=1 else -.0056),f'{x:.4f}',ha='center',color=teal,fontsize=10,weight='bold')
    a.set_ylim(.847,.884)
    a.set_xlim(-.25,2.25)
    a.set_xticks([0,1,2],['Hidden','Original\noutput','Updated\noutput'])
    a.set_xlabel('Fold-held linear readout R²',color=ink,labelpad=8)
    e=load('effects')
    e=e[(e.metric=='swap_12')&(e.control=='zero')].set_index('arm')
    b=load('paired')
    b=b[(b.control=='Times9')&(b.metric=='C_mean120')&(b.cohort=='all')&(b.band=='E1')].set_index('schedule')
    for ax in axes[1:]:
        ax.axvline(0,color=gray,ls='--',lw=1)
        ax.set_ylim(-.5,3.6)
        ax.grid(axis='x',color='#E2EAEF',linewidth=.8)
    def dot(ax,i,x,color):
        pt,lo,hi=x
        ax.errorbar(pt,3-i,xerr=[[pt-lo],[hi-pt]],fmt='o',color=color,capsize=3,ms=6,lw=1.8)
    ax=axes[1]
    for j,arm in enumerate(['Both','Level','NoWrite','Anchor']):
        dot(ax,j,e.loc[arm,['delta','low','high']].to_numpy(float)*1e3,teal if j==3 else ink)
    ax.set_yticks([3,2,1,0],['B15 Both','Level','NoWrite','Anchor'])
    ax.set_xlabel('NLL increase after swap  (× 10⁻³)',color=ink,labelpad=9)
    ax=axes[2]
    for j,k in enumerate(['shift1','shift2','shift3','shift_mean']):
        x=b.loc[k,['delta','low','high']].to_numpy(float)
        dot(ax,j,x,teal if x[0]>0 else amber)
    ax.set_yticks([3,2,1,0],['E1 • shift 1','E1 • shift 2','E1 • shift 3','E1 • mean'])
    ax.set_xlim(-.036,.039)
    ax.set_xlabel('Within-group change in C',color=ink,labelpad=9)
    fig.text(.031,.075,'A measures recovery of an auxiliary training score. B and C use paired vehicle intervals (95%, pointwise). Positive values favor the assigned model.',
             color=tone,fontsize=9.4)
    fig.savefig(ROOT/'reports'/'retention.png')
    plt.close(fig)


if __name__=='__main__':main()
