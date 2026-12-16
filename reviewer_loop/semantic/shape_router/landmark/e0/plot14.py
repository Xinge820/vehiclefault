"""Redraw the E0 comparison from the public summaries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np
from verify14 import load,ROOT,SEEDS

INK='#142f48'
OLD='#ac4c1c'
NEW='#007365'
BLUE='#225793'


def draw():
    effects=load('effects')
    a=effects[(effects.control=='zero')&(effects.scope=='E0')].set_index(['arm','metric'])
    t=load('scores')
    t=t[(t.schedule=='shift_mean')&(t.band=='all')].pivot(index='seed',columns='arm',values='C_mean120').loc[SEEDS]
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,5.2))
    fig.subplots_adjust(left=.15,right=.966,bottom=.235,top=.735,wspace=.32)
    fig.text(.035,.922,'E0 losses and whole-fleet ranking',fontsize=17,color=INK,weight='bold')
    fig.text(.035,.851,'Scania development vehicles    /    Three shifted inspection schedules    /    Six paired seeds',fontsize=10.5,color=INK)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7,labelsize=9,colors=INK)
    left.grid(axis='x',color='#dbe4ea',lw=.75)
    left.axvline(0,color=INK,lw=1)
    left.set_title('E0 minus the two alternatives',loc='left',fontsize=11.5,color=INK,weight='bold',pad=15)
    for j,k in enumerate(['failure','survived','gap']):
        for arm,dy,color,label in [('Parts',.13,OLD,'B13'),('Balanced',-.13,NEW,'B14')]:
            q=a.loc[(arm,k)]
            y=2-j+dy
            left.plot([q.low*1000,q.high*1000],[y,y],color=color,lw=2)
            left.scatter(q.delta*1000,y,marker='o',color=color,ec='white',s=66,zorder=4,label=label if not j else None)
    left.set_ylim(-.4,2.4)
    left.set_yticks([2,1,0],['Repair bin','Event-free bins','Total NLL'])
    left.xaxis.set_major_locator(MaxNLocator(6))
    left.set_xlabel('NLL difference × 1,000     ·     Lower favors E0',fontsize=9.5,labelpad=8,color=INK)
    left.legend(loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,ncol=2,fontsize=9)
    right.set_title('C-index by training seed',loc='left',fontsize=11.5,color=INK,weight='bold',pad=15)
    right.grid(axis='y',lw=.75,color='#dbe4ea')
    x=np.arange(6)
    for name,label,color,marker,off in [('Times9','TimesNet',BLUE,'s',-.16),('Parts','B13',OLD,'^',0),('Balanced','B14',NEW,'o',.16)]:
        right.scatter(x+off,t[name],color=color,marker=marker,s=52,ec='white',zorder=3,label=label)
    right.set_xticks(x,SEEDS)
    right.set_xlabel('Training seed     ·     Higher C is better',color=INK,fontsize=9.5,labelpad=8)
    right.yaxis.set_major_locator(MaxNLocator(5))
    right.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.3f}'))
    right.margins(y=.12)
    right.legend(loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,ncol=3,fontsize=9)
    fig.text(.035,.014,'Left bars are pointwise 95% vehicle-paired intervals. The C-index uses negative RMST120.',fontsize=9,color=INK)
    fig.savefig(ROOT/'reports/e0.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':draw()
