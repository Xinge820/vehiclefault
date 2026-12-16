"""Generate the public B15 comparison from aggregate tables only."""
from verify15 import ROOT,load,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    navy,muted,green,orange='#112E47','#526777','#067D79','#AF501E'
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),dpi=148)
    fig.subplots_adjust(left=.135,right=.977,bottom=.24,top=.757,wspace=.48)
    fig.text(.029,.91,'Do E1 and E2 predict better in their own groups?',color=navy,fontsize=17,weight='bold')
    fig.text(.03,.842,'Scania development vehicles    /    6 seeds    /    3 shifted schedules    /    paired 95% intervals',
             color=muted,fontsize=10)
    a=load('extra_effects')
    p=load('precision')
    for ix,ax in enumerate(axes):
        ax.axvline(0,c='#98AAB4',lw=1.1,ls='--')
        ax.set_ylim(-.52,3.52)
        ax.set_yticks(np.arange(4)[::-1])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both',length=0,pad=6,colors=muted,labelsize=9)
        ax.grid(axis='x',color='#e5ebed',lw=.7)
        ax.set_axisbelow(True)
        if ix==0:
            ax.set_title('A    Roles vs. forced alternatives',loc='left',color=navy,fontsize=11,weight='bold',pad=9)
            labels=['E1 vs. shared','E1 vs. E2','E2 vs. shared','E2 vs. E1']
            tasks=[('TimeShared','E1_nll'),('zero','E1_vs2'),('TimeShared','E2_nll'),('zero','E2_vs1')]
            table=a[a.arm=='Roles'].set_index(['control','metric'])
            values=[-1e6*table.loc[t,['delta','high','low']].to_numpy(dtype=float) for t in tasks]
            ax.set_xlim(-110,181)
            ax.set_xlabel('Decrease in NLL  (× 10⁻⁶)',labelpad=9,color=navy)
        else:
            ax.set_title('B    Ranking vs. original TimesNet',loc='left',color=navy,fontsize=11,weight='bold',pad=9)
            labels=['Phase','Roles','Both','Shuffle']
            table=p[(p.control=='Times9')&(p.draws==20000)].set_index('arm')
            values=table.loc[labels,['delta','all10_low','all10_high']].values
            ax.set_xlim(-.003,.022)
            ax.set_xlabel('Increase in C  (−RMST120)',labelpad=9,color=navy)
        ax.set_yticklabels(labels)
        for j,(v,low,high) in enumerate(values):
            col=navy if ix else green if j<2 else orange
            ax.errorbar(v,3-j,xerr=[[v-low],[high-v]],fmt='o',color=col,lw=1.7,capsize=3,ms=6)
            ax.text(v,3.19-j,format(v,'+.4f' if ix else '+.1f'),ha='center',color=col,fontsize=9)
    fig.text(.03,.053,'Positive values favor the candidate. A uses pointwise intervals. B adjusts jointly for ten contrasts. Roles and Both are exploratory.',
             color=muted,fontsize=9)
    fig.savefig(ROOT/'reports'/'specialists.png')
    plt.close(fig)


if __name__=='__main__':main()
