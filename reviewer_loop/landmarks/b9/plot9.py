"""Draw development comparisons using aggregate tables only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent/'reports'
INK = '#183048'
GRAY = '#486178'
TEAL = '#057668'
BLUE = '#375aa5'
GRID = '#dae3eb'


def draw():
    scores = pd.read_csv(R/'scores.csv')
    shifted = scores[scores.schedule=='shift_mean'].pivot(index='seed',columns='arm',values='C_mean120')
    contrasts = pd.read_csv(R/'paired.csv')
    contrasts = contrasts[(contrasts.metric=='C_mean120') & (contrasts.schedule=='shift_mean')]
    lookup = contrasts.set_index(['arm','control'])
    fig,(left,right) = plt.subplots(1,2,figsize=(12.,5.1),gridspec_kw=dict(width_ratios=[1.,1.06]))
    fig.subplots_adjust(left=.085,right=.95,bottom=.265,top=.715,wspace=.55)
    fig.text(.04,.90,'Scania    /    Does averaging four checkpoints improve ranking?',
             color=INK,fontsize=16,weight='bold')
    fig.text(.04,.835,'Development vehicles   ·   C-index from negative RMST120   ·   Equal weight for three shifted schedules',
             color=GRAY,fontsize=11)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=GRAY,pad=7)
        ax.set_axisbelow(True)
    left.set_title('Matched training runs',weight='bold',color=INK,loc='left',pad=14)
    left.grid(axis='y',color=GRID)
    left.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    for i,(name,color,old,arm) in enumerate([('SGS-MoE',TEAL,'Start','Dual9'),
                                              ('TimesNet',BLUE,'TimesStart','Times9')]):
        x = np.arange(3)+(i-.5)*.36
        y = shifted.loc[[42,1,2],[old,arm]].values
        left.plot(np.stack([x-.06,x+.06]),y.T,color=color,lw=1.6)
        left.scatter(x-.06,y[:,0],edgecolors=color,facecolors='white',s=58,lw=1.7,zorder=4)
        left.scatter(x+.06,y[:,1],color=color,s=58,label=name,zorder=4)
    left.set_xticks([0,1,2],['Seed 42','Seed 1','Seed 2'])
    left.margins(x=.14,y=.14)
    left.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.14),handletextpad=.2)
    right.set_title('Paired C-index difference',color=INK,loc='left',weight='bold',pad=14)
    right.grid(axis='x',color=GRID)
    right.axvline(0,color=GRAY,ls='--',lw=1.)
    groups = [('B9 vs TimesNet B9','Dual9','Times9',INK),
              ('SGS-MoE vs B8','Dual9','Start',TEAL),
              ('vs same epoch','Dual9','Dual9Raw',TEAL),
              ('TimesNet vs B8','Times9','TimesStart',BLUE),
              ('vs same epoch','Times9','Times9Raw',BLUE)]
    for j,(_,arm,control,color) in enumerate(groups):
        r = lookup.loc[(arm,control)]
        right.plot([r.low,r.high],[j,j],color=color,lw=2)
        right.scatter(r.delta,j,color=color,s=49,zorder=4)
        right.text(1.02,j,f'{r.delta:+.4f}',transform=right.get_yaxis_transform(),
                   va='center',fontsize=10,color=color,ha='left')
    right.set_xlim(auto=True)
    right.set_yticks(range(len(groups)),[row[0] for row in groups])
    right.set_ylim(len(groups)-.45,-.6)
    right.xaxis.set_major_locator(MaxNLocator(5))
    right.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    fig.text(.09,.052,'Open circles show B8. Filled circles show B9.',fontsize=10,color=GRAY)
    fig.text(.535,.052,'Pointwise 95% intervals resample vehicles with seeds fixed.',fontsize=10,color=GRAY)
    fig.savefig(R/'comparison.png',bbox_inches='tight',pad_inches=.20,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    draw()
