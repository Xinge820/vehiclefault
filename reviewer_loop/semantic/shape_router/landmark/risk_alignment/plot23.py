"""Distinguish the ranking effect from a modulation-specific gain."""
from verify23 import OUT,pd,Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
import os

font=Path(os.environ.get('CJK_FONT','/mnt/c/Windows/Fonts/msyh.ttc'))
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
else:plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']


def plot():
    paired=pd.read_csv(OUT/'paired.csv')
    interaction=pd.read_csv(OUT/'interaction.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,5.6),sharey=True)
    fig.subplots_adjust(left=.14,right=.955,bottom=.20,top=.72,wspace=.16)
    ink='#19334a'
    fig.text(.035,.895,'加入同组维修排序监督后，哪种融合受益？',fontsize=17,color=ink)
    fig.text(.035,.814,'同一模型加损失前后的 C 或命中率差值，正值表示改善。横线为逐项车辆配对 95% 区间。',fontsize=11,color=ink)
    groups=[('全体','all','C_mean120'),('中历史组内','E1','within_m'),('长历史组内','E1','within_l'),
            ('中历史先修','E1','mid_first'),('长历史先修','E1','long_first')]
    specs=[('Rank','Plain','原拼接','#006f70'),('RankFiLM','FiLM','FiLM','#98512a')]
    panels=[]
    for arm,ref,title,color in specs:
        t=paired[(paired.arm==arm)&(paired.control==ref)].set_index(['group','metric'])
        panels.append(t.loc[[(g,m) for _,g,m in groups]])
    xmax=110*max(abs(d[['low','high']].to_numpy()).max() for d in panels)
    for ax,(_,_,title,c),d in zip(axes,specs,panels):
        ax.set_title(title,color=c,fontsize=13)
        ax.axvline(0,ls='--',lw=1,color='#8295a2')
        for i,row in enumerate(d.itertuples()):
            ax.plot([100*row.low,100*row.high],[i,i],lw=2,color=c)
            ax.scatter([100*row.delta],[i],s=48,color=c)
            ax.text(100*row.delta,i-.19,f'{row.delta*100:+.3f}',color=c,ha='center',fontsize=10)
        ax.set(ylim=(4.48,-.57),xlim=(-xmax,xmax),yticks=range(5),
               yticklabels=[g[0] for g in groups],xlabel='差值（百分点）')
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#b6c6cd')
        ax.tick_params(length=0,pad=7,colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e6ecef')
    v=interaction[(interaction.group=='E1')&(interaction.metric=='within_m')].iloc[0]
    fig.text(.035,.038,f'六种子，三套开发日程。E1 中历史的两种增量之差（FiLM 减原拼接）为 {v.delta*100:+.3f} 个百分点，95% 区间 [{v.low*100:+.3f}, {v.high*100:+.3f}]。',color=ink,fontsize=10)
    fig.savefig(OUT/'alignment.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':plot()
