"""Recreate from aggregate reports only."""
from verify18 import OUT,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot():
    p=pd.concat([pd.read_csv(OUT/k/'paired.csv') for k in ['','reverse','strata','fold']])
    d=p[(p.control=='Anchor')&(p.group=='E1')]
    fig,axes=plt.subplots(1,3,figsize=(11,5.4))
    fig.subplots_adjust(left=.125,right=.98,bottom=.17,top=.78,wspace=.13)
    colors=['#086D70','#A44924','#385887']
    for j,(ax,key,title,col) in enumerate(zip(axes,['mid_first','long_first','cross'],
        ['Medium repaired first','Long repaired first','Both directions'],colors)):
        v=d[d.metric==key]
        y=np.arange(len(v))
        ax.axvline(0,color='#818995',lw=1)
        for i in [3.5,6.5,8.5]:ax.axhline(i,color='#d9dfe5',lw=.8)
        ax.hlines(y,v.low*100,v.high*100,color=col,lw=1.8,alpha=.59)
        ax.scatter(v.delta*100,y,s=32,color=col,zorder=3)
        ax.set_yticks(y,labels=v.arm if j==0 else ['']*len(y))
        ax.set_ylim(len(y)-.5,-.5)
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color=col,pad=10)
        ax.tick_params(length=0,labelsize=10,pad=6)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.grid(axis='x',color='#edf0f3')
        ax.set_axisbelow(True)
    fig.text(.035,.92,'E1 ordering across history lengths',fontsize=18,weight='bold',color='#182B41')
    fig.text(.035,.048,'Change from B16 in percentage points   /   Six seeds, three schedules   /   Pointwise 95% paired vehicle intervals   /   Panel scales differ',fontsize=10,color='#445368')
    fig.savefig(OUT/'medium.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':plot()
