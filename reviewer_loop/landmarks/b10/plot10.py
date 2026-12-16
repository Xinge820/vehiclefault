"""Aggregate-only plot of six-seed ranking effects and uncertainty."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

ROOT=Path(__file__).resolve().parent/'reports'
INK='#102D43'
TEXT='#435F73'
TEAL='#007669'
ORANGE='#B65718'
PALE='#D9E2E8'
SEEDS = [42,1,2,3,4,5]


def plot():
    scores = pd.read_csv(ROOT/'scores.csv')
    shifted = scores[scores.schedule=='shift_mean'].pivot(index=['band','seed'],columns='arm',values='C_mean120')
    result = pd.read_csv(ROOT/'paired.csv')
    tab = result[(result.metric=='C_mean120')&(result.cohort=='all')].set_index(['band','arm','control'])
    fig,axes = plt.subplots(1,2,figsize=(12.8,5.7),sharey=True)
    fig.subplots_adjust(top=.72,bottom=.26,left=.176,right=.964,wspace=.20)
    fig.text(.038,.913,'Scania    /    Paired C-index differences across six seeds',
             weight='bold',size=16,color=INK)
    fig.text(.038,.851,'Three shifted inspection schedules   ·   Risk ranked by negative RMST120   ·   Positive values favor the first model',
             size=10.8,color=TEXT)
    pairs=[('Dual9','Times9'),('Coord','Times9'),('Coord','Dual9')]
    labels=['B9 vs TimesNet','B10 vs TimesNet','B10 vs B9']
    for ax,band,title in zip(axes,['all','short'],['All eligible vehicles','Both vehicles have 4–12 readings']):
        ax.set_title(title,color=INK,weight='bold',size=12,loc='left',pad=14)
        ax.spines[:].set_visible(False)
        ax.set_yticks([0,1,2],labels)
        ax.set_ylim(2.46,-.55)
        ax.tick_params(length=0,pad=7,labelcolor=TEXT)
        ax.tick_params(axis='y',labelsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=PALE,lw=.8)
        ax.axvline(0,color='#5C7286',ls='--',lw=1)
        x = shifted.loc[band].loc[SEEDS]
        bound = 0
        for i,(arm,control) in enumerate(pairs):
            gap = x[arm]-x[control]
            r = tab.loc[(band,arm,control)]
            np.testing.assert_allclose(gap.mean(),r.delta,rtol=0,atol=1e-10)
            bound=max(bound,abs(r.low),abs(r.high),gap.abs().max())
            for group,color,dy,marker in [(gap.iloc[:3],ORANGE,-.23,'o'),(gap.iloc[3:],TEAL,-.09,'^')]:
                ax.scatter(group,np.full(3,i+dy),c=color,s=39,marker=marker,edgecolors='white',linewidths=.55,zorder=4)
            ax.plot([r.low,r.high],[i+.125]*2,color=INK,lw=2,zorder=3)
            ax.scatter(r.delta,i+.125,color=INK,s=48,marker='D',zorder=4)
            ax.text(r.delta,i+.31,f'{r.delta:+.4f}',color=INK,ha='center',va='center',fontsize=9)
        ax.set_xlim(-bound*1.15,bound*1.15)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    handles=[Line2D([0],[0],marker='o',color=ORANGE,ls='none',label='Seeds 42, 1, 2'),
             Line2D([0],[0],marker='^',color=TEAL,ls='none',label='Seeds 3, 4, 5'),
             Line2D([0],[0],marker='D',color=INK,label='Mean and pointwise 95% vehicle interval')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.072),frameon=False,ncol=3,labelcolor=TEXT)
    fig.text(.038,.035,'Development data only. Horizontal scales differ. The four simultaneous B10 intervals are reported in the table.',size=9.8,color=TEXT)
    fig.savefig(ROOT/'paired.png',dpi=135,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


if __name__=='__main__':
    plot()
