"""Plot the predeclared ranking comparison from the public summaries."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent


def draw(dest):
    scores=pd.read_csv(dest/'scores.csv')
    matched=pd.read_csv(dest/'matched.csv')
    primary=matched[(matched.schedule=='shift_mean')&(matched.metric=='C_mean120')]
    ink='#162c46'
    gray='#495e76'
    palette={'Clock':'#007968','Start':'#92521d','TimesNet7':'#344d85'}
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,4.8),gridspec_kw=dict(width_ratios=[1.,1.1]))
    fig.subplots_adjust(left=.09,right=.955,bottom=.255,top=.725,wspace=.33)
    fig.text(.04,.906,'Scania    /    Ranking at shifted inspection ages',color=ink,weight='bold',fontsize=16)
    fig.text(.04,.835,'C-index from negative restricted mean survival time, averaged over three schedules.',color=gray,fontsize=11)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,color=gray,labelcolor=gray,pad=7)
        ax.set_axisbelow(True)
    left.set_title('Paired training seeds',color=ink,loc='left',size=12,weight='bold',pad=12)
    left.grid(axis='y',color='#dfE5ea')
    left.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    for arm,offset in zip(palette,[-.08,0,.08]):
        x=scores[(scores.arm==arm)&(scores.schedule=='shift_mean')].set_index('seed')
        y=x.loc[[42,1,2],'C_mean120']
        left.scatter(np.arange(3)+offset,y,c=palette[arm],s=56,label=arm.replace('7',''),zorder=3)
        left.axhline(y.mean(),color=palette[arm],lw=1.4,alpha=.7,ls='--')
    left.set_xticks([0,1,2],['Seed 42','Seed 1','Seed 2'])
    left.set_xlim(-.45,2.45)
    left.margins(y=.18)
    left.legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,ncol=3,handletextpad=.2,columnspacing=1)
    right.set_title('Difference vs TimesNet',color=ink,loc='left',size=12,weight='bold',pad=12)
    right.axvline(0,color=gray,lw=1,ls='--')
    right.grid(axis='x',color='#dfe5ea')
    for j,row in enumerate(primary.itertuples()):
        y=1-j
        color=palette[row.arm]
        right.plot([row.sim_low,row.sim_high],[y,y],lw=1.4,color=color,marker='|',markersize=9)
        right.plot([row.low,row.high],[y,y],lw=5,color=color,alpha=.4)
        right.scatter(row.delta,y,s=55,color=color,zorder=4)
        right.text(row.delta,y+.17,f'{row.delta:+.4f}',color=color,ha='center',weight='bold')
    right.set_yticks([1,0],primary.arm)
    right.set_ylim(-.46,1.58)
    right.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    right.xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.text(.555,.105,'Thick lines show pointwise 95% intervals.',fontsize=9,color=gray)
    fig.text(.555,.063,'Thin lines cover all 16 contrasts simultaneously.',fontsize=9,color=gray)
    fig.text(.04,.037,'Dashed horizontal lines show model means.',fontsize=9,color=gray)
    fig.savefig(dest/'ranking.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw(HERE/'reports')
