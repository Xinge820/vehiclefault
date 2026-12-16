"""Rebuild the training diagnostics with aggregate CSV files only."""
from verify20 import OUT,pd,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot():
    g=pd.read_csv(OUT/'gradient.csv')
    exp=pd.read_csv(OUT/'exposure.csv')
    x=g[g.arm=='Plain'].merge(exp,on=['seed','step','schedule'],validate='many_to_one')
    x['event']=x.repairs_mid>0
    names=['Global','Local','Dual','Fusion','MLP']
    tab=x.groupby(['layer','event']).opposed.mean().unstack().loc[names]*100
    h=g[g.arm=='Align'].groupby('layer')[['opposed','opposed_after']].mean().loc[names]*100
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.7))
    fig.subplots_adjust(top=.74,left=.15,right=.97,bottom=.24,wspace=.14)
    fig.text(.04,.90,'How often does the shared gradient oppose medium-history E1?',weight='bold',fontsize=15,color='#192F48')
    for j,(ax,v,title,keys) in enumerate(zip(axes,[tab,h],['Plain training by event exposure','Align on the same backward pass'],
                        [['No repair in group','At least one repair'],['Before correction','After correction']])):
        for k,y in enumerate(v.values.T):
            t=np.arange(5)+(k-.5)*.34
            ax.barh(t,y,height=.3,label=keys[k],color=['#B64D29','#13766D'][k])
            for z,value in zip(t,y):
                ax.text(value+.45,z,f'{value:.1f}',fontsize=9,va='center')
        ax.set_yticks(np.arange(5),['Global','Local','Dual fusion','Semantic fusion','Shared MLP'] if not j else ['']*5)
        ax.set_ylim(4.55,-.55)
        ax.set_xlim(0,43)
        ax.set_xticks([0,10,20,30,40],['0','10%','20%','30%','40%'])
        ax.set_title(title,loc='left',pad=12,fontsize=11,weight='bold')
        ax.tick_params(length=0,pad=6)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.12),fontsize=9,ncol=2,frameon=False)
        for s in ax.spines.values():s.set_visible(False)
    fig.text(.04,.037,'384 batches per arm. Exposure uses fixed B16 routes. Gradient direction uses current routes before clipping and AdamW.',fontsize=9,color='#324963')
    fig.savefig(OUT/'gradient.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':plot()
