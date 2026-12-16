"""Show the familywise intervals for the matched development comparisons."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

ROOT = Path(__file__).resolve().parent/'reports'


def render():
    d = pd.read_csv(ROOT/'matched.csv')
    fig, axes = plt.subplots(1,3,figsize=(11,5.1))
    fig.subplots_adjust(left=.187,right=.97,top=.74,bottom=.18,wspace=.25)
    fig.text(.035,.91,'SGS-MoE vs. TimesNet   /   Scania development data',size=16,weight='bold',color='#163951')
    fig.text(.035,.838,'Right of zero favors SGS-MoE. Both models receive the same type of survival-head update.',size=10,color='#42586b')
    metrics = [('C_mean120','C-index gain',1),('IBS','IBS reduction',-1),('event_RMSE','RMSE reduction',-1)]
    rows = [('','Original'),('Cal','Calibration'),('Head','Linear refit'),('Pool','Temporal pooling')]
    for ax,(metric,title,sign) in zip(axes,metrics):
        ax.axvline(0,color='#63798e',lw=1,ls='--')
        ax.axhline(4.8,color='#cbd6df',lw=.9)
        ax.set_title(title,size=11,color='#163951',weight='bold')
        ax.set_ylim(-.45,10.3)
        for top,key,name,color in [(9,'plan','SELECTION','#385e91'),(3.55,'shift_mean','SHIFTED MEAN','#00796d')]:
            if ax is axes[0]:
                ax.text(-.06,top+.7,name,transform=ax.get_yaxis_transform(),ha='right',size=9,color=color,weight='bold')
            for i,(suffix,label) in enumerate(rows):
                y = top-i
                g = d[(d.arm=='Combined'+suffix)&(d.schedule==key)&(d.metric==metric)]
                assert len(g)==1
                r = g.iloc[0]
                ax.plot([sign*r.sim_low,sign*r.sim_high],[y,y],lw=2.4,color=color,solid_capstyle='round')
                ax.scatter(sign*r.delta,y,s=48,edgecolor='white',facecolor=color,zorder=3)
                if ax is axes[0]:
                    ax.text(-.06,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),size=10,color='#1b3446')
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#cbd6df')
        ax.set_yticks([])
        ax.tick_params(axis='x',colors='#42586b',length=0,pad=7,labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.margins(x=.1)
    fig.text(.035,.048,'95% simultaneous intervals for 32 contrasts, including C120. Three seeds. RMSE covers only repairs observed within 120 units.',size=9,color='#42586b')
    fig.savefig(ROOT/'matched.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    render()
