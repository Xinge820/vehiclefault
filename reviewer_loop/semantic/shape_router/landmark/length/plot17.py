"""Compute the figure from public aggregates."""
from verify17 import OUT,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot():
    a=pd.read_csv(OUT/'paired.csv')
    b=pd.read_csv(OUT/'guard/paired.csv')
    vals=pd.concat([a,b])
    table=vals[(vals.control=='Anchor')&(vals.group=='E1')].set_index(['arm','metric'])
    colors=['#0A7971','#B15826']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.8),dpi=140)
    fig.subplots_adjust(left=.098,right=.96,top=.723,bottom=.255,wspace=.37)
    navy='#17324A'
    fig.text(.035,.9,'E1 ranking across medium and long histories',fontsize=17,color=navy,weight='bold')
    fig.text(.035,.817,'Six seeds and three shifted inspection schedules  /  Scania development vehicles',fontsize=10.5,color='#526777')
    for panel in (ax,bx):
        panel.spines[:].set_visible(False)
        panel.tick_params(axis='both',length=0,pad=7,labelsize=9,colors=navy)
        panel.set_axisbelow(True)
    ax.set_title('A    Cross-length concordance',loc='left',pad=12,weight='bold',fontsize=11,color=navy)
    d=pd.read_csv(OUT/'cross.csv').groupby(['schedule','arm']).cross.mean().unstack()
    for off,arm,label,c in [(-.09,'Times9','TimesNet',navy),(.09,'Anchor','B16 Anchor',colors[0])]:
        ax.scatter(np.arange(3)+off,d[arm],s=50,c=c,label=label)
        for i,x in enumerate(d[arm]):ax.text(i+off,x+.002,f'{x:.3f}',ha='center',fontsize=9,color=c)
    ax.set_xticks(range(3),['Shift 1','Shift 2','Shift 3'])
    ax.set_xlim(-.39,2.39)
    ax.set_ylim(.763,.829)
    ax.grid(axis='y',color='#E2EBED')
    ax.legend(ncol=2,frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.13))
    bx.set_title('B    Change vs. Anchor by repair order',loc='left',pad=12,weight='bold',fontsize=11,color=navy)
    bx.axvline(0,ls='--',lw=1,color='#92A5B0')
    for j,k in enumerate(['mid_first','long_first']):
        for i,arm in enumerate(['Near','Cross','Guard','Close']):
            row=table.loc[(arm,k)]
            y=3-i+(.13 if j==0 else -.13)
            bx.errorbar(row.delta*100,y,xerr=[[100*(row.delta-row.low)],[100*(row.high-row.delta)]],
                        fmt='o',ms=5,capsize=3,color=colors[j],label=['Medium first','Long first'][j] if i==0 else None)
    bx.set_yticks(range(4),['Close','Guard','Cross','Near'])
    bx.set_ylim(-.5,3.6)
    bx.legend(ncol=2,frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.13))
    fig.text(.035,.045,'Medium = 13–24 records. Long = 25–32. Panel B shows percentage points and pointwise vehicle-paired 95% intervals.',
             fontsize=9.3,color='#526777')
    fig.savefig(OUT/'length.png')
    plt.close(fig)


if __name__=='__main__':plot()
