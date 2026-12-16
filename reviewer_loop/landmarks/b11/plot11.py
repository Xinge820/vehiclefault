"""Public-data plot, generated from released estimates only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
R=HERE/'reports'
DARK='#162d43'
BLUE='#22599a'
TEAL='#007e75'
GOLD='#bd5b12'


def main():
    fig=plt.figure(figsize=(11,5.3))
    gs=fig.add_gridspec(1,2,left=.092,bottom=.21,top=.76,right=.975,wspace=.43,width_ratios=[1.15,1])
    l=fig.add_subplot(gs[0,0])
    r=fig.add_subplot(gs[0,1])
    fig.text(.03,.935,'Scania   /   Paired C-index differences',fontsize=17,color=DARK,weight='bold')
    fig.text(.03,.883,'Six training seeds   •   Development vehicles   •   Higher values favor the dual encoder',
             fontsize=10,color=DARK)
    for ax in (l,r):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dde4e9',lw=.7)
        ax.axvline(0,color=DARK,lw=1)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=9,colors=DARK)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if abs(v)<1e-8 else f'{v:+.3f}'))
        ax.set_xlabel('Difference in C',color=DARK,labelpad=8)
    l.set_title('Matched comparison with TimesNet',loc='left',fontsize=11,color=DARK,weight='bold',pad=10)
    s=pd.read_csv(R/'paired.csv')
    s=s[(s.metric=='C_mean120')&(s.cohort=='all')&(s.band=='all')]
    for arm,ref,color,dy in [('Coord','Times9',BLUE,.13),('Dual11','Times11',TEAL,-.13)]:
        a=s[(s.arm==arm)&(s.control==ref)].set_index('schedule')
        for y,k in enumerate(['shift_mean','shift3','shift2','shift1']):
            row=a.loc[k]
            l.plot([row.low,row.high],[y+dy]*2,color=color,lw=2,solid_capstyle='round')
            l.scatter(row.delta,y+dy,s=54,color=color,ec='white',lw=.8,zorder=4)
    l.set_ylim(-.45,3.52)
    l.set_yticks(range(4),['Mean','Shift 3','Shift 2','Shift 1'])
    l.axhline(.5,color='#dde4e9',lw=.7)
    l.legend(handles=[Line2D([],[],color=c,marker='o',label=t) for c,t in
                      [(BLUE,'Original inputs'),(TEAL,'Rescaled inputs')]],
             ncol=2,loc='lower center',bbox_to_anchor=(.50,-.36),frameon=False,fontsize=9)
    r.set_title('Shift 1 by history length, original inputs',loc='left',fontsize=11,color=DARK,weight='bold',pad=10)
    t=pd.read_csv(HERE/'audit/groups.csv')
    t=t[(t.schedule=='shift1')&(t.variable=='length_pair')].set_index('group')
    y=np.arange(9)[::-1]
    v=t.loc[range(9),'contribution'].values
    r.barh(y,v,color=[GOLD if x<0 else BLUE for x in v],height=.65)
    bands=['4–12','13–24','25–32']
    r.set_yticks(y,[f'{x}   /   {z}' for x in bands for z in bands])
    r.set_ylim(-.6,8.6)
    for pos in [2.5,5.5]:
        r.axhline(pos,color='#dde4e9',lw=.7)
    r.set_xlabel('Contribution to the overall difference',color=DARK,labelpad=8)
    r.set_xticks([-.003,-.0015,0,.0015,.003])
    r.xaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if abs(v)<1e-8 else f'{v:+.4f}'.rstrip('0')))
    fig.text(.80,.035,'First repair   /   other vehicle  (readings)',ha='center',color=DARK,fontsize=9)
    fig.text(.28,.012,'Pointwise 95% vehicle bootstrap intervals',ha='center',color=DARK,fontsize=8)
    fig.savefig(R/'comparison.png',dpi=165,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
