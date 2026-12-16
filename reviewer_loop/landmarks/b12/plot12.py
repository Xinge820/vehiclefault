"""Draw paired comparisons from the released B12 aggregate tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np
from verify12 import ROOT,SEEDS,csv,SHIFTS

INK='#192e46'
BLUE='#175797'
TEAL='#007868'
ORANGE='#b55516'


def main():
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),gridspec_kw={'width_ratios':[1.13,1]})
    fig.subplots_adjust(left=.162,right=.976,top=.73,bottom=.205,wspace=.49)
    fig.text(.025,.924,'Global smoothing with the original Local encoder',fontsize=17,color=INK,weight='bold')
    fig.text(.025,.852,'Scania development data    /    C-index based on negative RMST120    /    6 matched seeds',
             fontsize=10.5,color=INK)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=9,colors=INK)
        ax.grid(axis='x',color='#e1e6ea')
        ax.axvline(0,color=INK,lw=1.)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:+.3f}' if x else '0'))
    a,z=axes
    a.set_title('Mean of the three shifts',fontsize=11,color=INK,loc='left',pad=12,weight='bold')
    p=csv('reports/paired')
    p=p[(p.cohort=='all')&(p.schedule=='shift_mean')&(p.metric=='C_mean120')&(p.arm=='Smooth')]
    scores=csv('reports/scores')
    keys=[('middle','Times9'),('middle','Coord'),('all','Times9'),('all','Coord')]
    labels=['Middle vs TimesNet','Middle vs B10','All vs TimesNet','All vs B10']
    for j,(band,control) in enumerate(keys):
        y=3-j
        c=BLUE if control=='Times9' else TEAL
        row=p[(p.band==band)&(p.control==control)].iloc[0]
        a.plot([row.sim_low,row.sim_high],[y,y],color=c,lw=2)
        a.scatter(row.delta,y,s=60,ec='white',color=c,zorder=5)
        t=scores[(scores.band==band)&(scores.schedule=='shift_mean')].pivot(index='seed',columns='arm',values='C_mean120')
        diff=(t.Smooth-t[control]).loc[SEEDS]
        a.scatter(diff,y+.19+np.arange(6)*.014,s=15,color=c,alpha=.65,lw=0)
    a.set_yticks(range(4),labels[::-1])
    a.axhline(1.6,lw=.8,color='#d9e1ea')
    a.set_ylim(-.38,3.57)
    a.set_xlabel('B12 minus comparator',labelpad=11,color=INK)
    z.set_title('Both vehicles have 13–24 readings',fontsize=11,color=INK,loc='left',pad=12,weight='bold')
    for j,k in enumerate(SHIFTS):
        sub=scores[(scores.band=='middle')&(scores.schedule==k)].pivot(index='seed',columns='arm',values='C_mean120')
        for arm,y,c,label in [('Coord',.12,ORANGE,'B10'),('Smooth',-.12,BLUE,'B12')]:
            delta=(sub[arm]-sub.Times9).loc[SEEDS]
            z.scatter(delta,2-j+y+np.linspace(-.07,.07,6),s=16,color=c,alpha=.48,lw=0)
            z.scatter(delta.mean(),2-j+y,s=63,ec='white',color=c,marker='D',zorder=3,label=label if j==0 else None)
    z.set_ylim(-.4,2.44)
    z.set_yticks([2,1,0],['Shift 1','Shift 2','Shift 3'])
    z.set_xlabel('Dual encoder minus TimesNet',labelpad=11,color=INK)
    z.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.245),fontsize=9,ncol=2)
    fig.text(.093,.04,'Small dots show seeds. Lines show simultaneous 95% intervals.',fontsize=9,color=INK)
    fig.savefig(ROOT/'reports/comparison.png',dpi=145,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
