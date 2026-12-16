"""Primary comparisons and paired effects on two directions of ordering."""
from verify26 import OUT,pd,Path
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
    fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.6),gridspec_kw=dict(width_ratios=[1.12,1]))
    fig.subplots_adjust(left=.16,right=.965,top=.74,bottom=.21,wspace=.46)
    ink='#153247'
    green='#047568'
    orange='#b14d27'
    fig.text(.03,.90,'共享风险监督与维修排序  /  六种子开发验证',fontsize=18,color=ink)
    fig.text(.03,.82,'左图比较全体车辆的排序。右图只看 E1 中、长历史车对，分别统计哪一辆车先维修。',fontsize=11,color=ink)
    q=pd.read_csv(OUT/'paired.csv').dropna(subset=['main7_p']).set_index(['arm','control'])
    x=pd.read_csv(OUT/'cross.csv')
    for j,(arm,label) in enumerate([('Shared','监督 Base'),('Routed','监督最终输出')]):
        for k,ref in enumerate(['Times9','TimesAux','Center']):
            row=q.loc[(arm,ref)]
            y=j*3+k
            color=green if k<2 else orange
            a.plot([100*row.main7_low,100*row.main7_high],[y,y],color=color,lw=2.3)
            a.scatter(row.delta*100,y,c=color,s=48,zorder=3)
    a.set(yticks=np.arange(6),yticklabels=[f'{t} − {r}' for t in ['Base','最终'] for r in ['TimesNet','TimesAux','Center']],ylim=(5.7,-.7))
    a.set_title('全体 C 差值与七项同时 95% 区间',fontsize=12,color=ink,pad=12)
    a.set_xlabel('百分点，正值表示领先')
    for j,(arm,ref) in enumerate([('Shared','Center'),('Routed','Center'),('TimesAux','TimesPlain')]):
        for k,metric in enumerate(['mid_first','long_first']):
            c=orange if k==0 else green
            m=x.pivot_table(index='seed',columns='arm',values=metric)
            shift=100*(m[arm]-m[ref])
            y=j*2+k
            b.scatter(shift,y+np.linspace(-.15,.15,6),color=c,s=22,alpha=.55)
            b.scatter(shift.mean(),y,s=78,marker='D',color=c,edgecolor='white',zorder=3)
    b.set(yticks=np.arange(6),yticklabels=[f'{t} · {r}' for t in ['Base','最终','TimesNet'] for r in ['中先修','长先修']],ylim=(5.7,-.7))
    b.set_title('加监督后相对各自普通续训的变化',fontsize=12,color=ink,pad=12)
    b.set_xlabel('百分点，菱形为六种子均值')
    for ax in [a,b]:
        ax.tick_params(length=0,pad=6,colors=ink)
        ax.axvline(0,ls='--',color='#8295a2',lw=1)
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#a6bac4')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e5edf1')
        ax.margins(x=.1)
    fig.text(.03,.046,'主 C 使用负 RMST120。每个种子等权平均三套平移日程。区间按车辆配对重抽 1,000 次，固定六个种子。',fontsize=10,color='#465e72')
    fig.savefig(OUT/'base_target.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':plot()
