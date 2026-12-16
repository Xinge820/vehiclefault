"""Two linked scales for the absolute goal and the matched differences."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
ROOT=Path(__file__).resolve().parent

def draw(summary,paired,scores):
    names={'B2':'B2 baseline','rank':'Ranking loss','levels':'Extra inputs',
           'both':'Inputs + ranking','rotate':'Rotating training ages'}
    sums=summary.query("metric=='C_mean120'").set_index('arm')
    diffs=paired.query("reference=='B2' and metric=='C_mean120'").set_index('arm')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1.45,1]})
    fig.subplots_adjust(left=.195,right=.946,top=.74,bottom=.245,wspace=.28)
    dark='#182e42'
    fig.text(.03,.908,'Scania   /   Prospective repair ranking',weight='bold',fontsize=16,color=dark)
    fig.text(.03,.84,'2,941 validation vehicles     •     146 repairs by 120     •     330,702 comparable pairs',
             color='#46566b',fontsize=10.5)
    for a,title in [(ax,'C-index  ·  negative restricted mean'),(bx,'Paired change from B2')]:
        a.set_title(title,loc='left',fontsize=11,weight='bold',pad=12,color=dark)
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis='x',color='#e0e5e9')
        a.tick_params(axis='both',length=0,pad=7,labelcolor=dark,labelsize=10)
        a.set_ylim(-.55,4.55)
    ax.set_yticks(range(4,-1,-1),list(names.values()))
    bx.set_yticks([])
    ax.set_xlim(.70,.925)
    ax.set_xticks([.70,.75,.80,.85,.90])
    ax.axvline(.90,ymax=.87,color='#a15030',ls='--',lw=1.4)
    ax.text(.90,4.28,'Goal',fontsize=9,color='#a15030',ha='center')
    bx.axvline(0,color='#718196',lw=1.2)
    large=max(.02,np.abs(diffs[['lo','hi']].to_numpy()).max()*1.18)
    bx.set_xlim(-large,large)
    bx.set_xticks(np.linspace(-.02,.02,5))
    bx.xaxis.set_major_formatter(FormatStrFormatter('%+.2f'))
    for y,name in zip(range(4,-1,-1),names):
        color=['#5c6879','#176f7a'][name!='B2']
        s=sums.loc[name]
        assert np.isclose(scores[scores.arm==name].C_mean120.mean(),s['mean'])
        ax.text(.854,y,f"{s['mean']:.4f}",ha='center',va='center',fontsize=10,color=dark)
        for a,table,k in [(ax,sums,'mean'),(bx,diffs,'delta')]:
            if name not in table.index:
                a.text(.002,y,'Reference',va='center',fontsize=9,color='#56667b')
                continue
            r=table.loc[name]
            a.plot([r.lo,r.hi],[y,y],lw=2.7,c=color,solid_capstyle='round')
            a.scatter(r[k],y,s=62,color=color,edgecolor='white',linewidth=1.1,zorder=5)
    fig.text(.03,.08,'Three-seed mean and 95% vehicle bootstrap intervals. Checkpoint selection used these vehicles. Independent test data remain sealed.',
             fontsize=9.4,color='#45566a')
    for ext in ['png','pdf']:
        fig.savefig(ROOT/('comparison.'+ext),dpi=180)
    plt.close(fig)
if __name__=='__main__':
    draw(*(pd.read_csv(ROOT/(stem+'.csv')) for stem in ['summary','paired','scores']))
