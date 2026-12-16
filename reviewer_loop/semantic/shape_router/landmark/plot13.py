"""Aggregate results only. No vehicle identifiers or model checkpoints."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from verify13 import ROOT,load

INK='#142f48'
BLUE='#225793'
GREEN='#007365'
GOLD='#ac4c1c'


def main():
    shape=load('shape')
    shape=shape[(shape.control=='zero')&(shape.window=='grid')&(shape.cohort=='all')]
    paired=load('paired')
    paired=paired.dropna(subset=['sim_low'])
    fig,(a,b)=plt.subplots(1,2,figsize=(11.7,5.0))
    fig.subplots_adjust(left=.141,right=.976,top=.745,bottom=.22,wspace=.56)
    fig.text(.03,.924,'Shape supervision in the B10 dual encoder',color=INK,fontsize=17,weight='bold')
    fig.text(.03,.85,'Three shifted inspection schedules   /   Six matched training seeds   /   Scania development vehicles',
             color=INK,fontsize=10.5)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',lw=.75,color='#dbe4ea')
        ax.axvline(0,color=INK,lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,i: f'{v:+.3f}' if v else '0'))
        ax.tick_params(length=0,pad=6,labelsize=9,colors=INK)
    a.set_title('Subsequent directness, E1 minus E2',loc='left',color=INK,fontsize=11,weight='bold',pad=14)
    for j,outcome in enumerate(['hist','rate']):
        for arm,color,label,dy in [('Coord',BLUE,'B10',.21),('Parts',GREEN,'B13',0),('Rule',GOLD,'Rule',-.21)]:
            t=shape[(shape.arm==arm)&(shape.outcome==outcome)].iloc[0]
            y=1-j+dy
            a.plot([t.sim_low,t.sim_high],[y,y],color=color,lw=2.)
            a.scatter(t.delta,y,s=57,color=color,ec='white',zorder=3,label=label if j==0 else None)
    a.set_yticks([1,0],['Histogram','Counter rate'])
    a.set_ylim(-.45,1.45)
    a.set_xlabel('Adjusted difference across five 12-unit intervals',fontsize=9,color=INK,labelpad=8)
    a.legend(frameon=False,fontsize=9,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.24))
    b.set_title('Ranking, B13 minus comparator',loc='left',color=INK,fontsize=11,weight='bold',pad=14)
    labels=[]
    for j,(band,model) in enumerate([('all','Times9'),('all','Coord'),('middle','Times9'),('middle','Coord')]):
        t=paired[(paired.band==band)&(paired.control==model)].iloc[0]
        labels.append(('All' if band=='all' else '13–24')+' vs '+('TimesNet' if model=='Times9' else 'B10'))
        color=BLUE if model=='Coord' else GREEN
        b.plot([t.sim_low,t.sim_high],[3-j]*2,color=color,lw=2.)
        b.scatter(t.delta,3-j,color=color,ec='white',s=57,zorder=3)
    b.set_yticks(range(4),labels[::-1])
    b.set_ylim(-.45,3.45)
    b.set_xlabel('C-index difference based on negative RMST120',fontsize=9,color=INK,labelpad=8)
    fig.text(.766,.036,'Bars show simultaneous 95% intervals within each family.',fontsize=9,ha='center',color=INK)
    fig.savefig(ROOT/'reports/shape_and_ranking.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
