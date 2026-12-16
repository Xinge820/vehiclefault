"""Plot public, vehicle-paired differences against the same B16 checkpoint."""
from verify19 import OUT,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot():
    p=pd.concat([pd.read_csv(OUT/k/'paired.csv') for k in ['','matched','contrast']])
    d=p[(p.control=='Anchor')&(p.group=='E1')]
    fig,axes=plt.subplots(1,4,figsize=(12,5.4))
    fig.subplots_adjust(left=.13,right=.98,bottom=.17,top=.78,wspace=.15)
    for j,(ax,key,title,col) in enumerate(zip(axes,['within_m','within_l','mid_first','long_first'],
        ['Within medium','Within long','Medium first','Long first'],['#086D70','#365997','#086D70','#365997'])):
        v=d[d.metric==key]
        y=np.arange(len(v))
        ax.axvline(0,color='#818995',lw=1)
        for i in [3.5,7.5]:ax.axhline(i,color='#d9dfe5',lw=.8)
        ax.hlines(y,v.low*100,v.high*100,color=col,lw=1.8,alpha=.55)
        ax.scatter(v.delta*100,y,s=30,color=col,zorder=3)
        ax.set_yticks(y,labels=v.arm if j==0 else ['']*len(y))
        ax.set_ylim(len(y)-.5,-.5)
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color=col,pad=10)
        ax.tick_params(length=0,labelsize=10,pad=6)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.grid(axis='x',color='#edf0f3')
        ax.set_axisbelow(True)
    fig.text(.035,.92,'E1 risk ordering within and across history lengths',fontsize=17,weight='bold',color='#182B41')
    fig.text(.035,.048,'Change from B16 in percentage points   /   Six seeds, three schedules   /   Pointwise 95% paired vehicle intervals   /   Panel scales differ',fontsize=10,color='#445368')
    fig.savefig(OUT/'encoding.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':plot()
