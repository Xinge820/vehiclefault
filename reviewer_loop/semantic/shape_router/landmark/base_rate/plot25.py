"""Display matched seed changes and the difference between centering and specialization."""
from verify25 import OUT,pd,Path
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
    def combine(name):
        a,b=[pd.read_csv(f/(name+'.csv')) for f in [OUT,OUT/'center']]
        return pd.concat([a,b[b.stage=='Center']],ignore_index=True)
    t=combine('paths')
    s=pd.read_csv(OUT/'specialty.csv')
    arms=['Plain','Slow','Frozen','Center']
    labels=['普通续训','共享层慢学','冻结共享层','共同修正移入 Base']
    colors=['#355776','#026f67','#924925','#765685']
    ink='#152f41'
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.6),gridspec_kw=dict(width_ratios=[1.1,1]))
    fig.subplots_adjust(left=.15,right=.965,top=.72,bottom=.21,wspace=.27)
    fig.text(.035,.893,'共享任务层与专家分工  /  六种子开发验证',fontsize=17,color=ink)
    fig.text(.035,.81,'左图为各种子相对普通续训的变化。右图为固定 E1、E2 车组后互换专家的代价。',fontsize=11,color=ink)
    v=t[(t.group=='medium')&(t['mode']=='Full')].pivot_table(index='seed',columns='stage',values='C')
    a.set_title('E1 中等历史组内 C 差值',fontsize=12,color=ink)
    b.set_title('E1 与 E2 互换后的 NLL 增量',fontsize=12,color=ink)
    for j,arm in enumerate(arms):
        c=colors[j]
        diff=(v[arm]-v.Plain)*100
        if j:a.scatter(diff,j+np.linspace(-.105,.105,6),s=24,alpha=.6,color=c)
        a.scatter(diff.mean(),j,s=80,marker='D',color=c,edgecolor='white',lw=1,zorder=3)
        row=s[(s.stage==arm)&(s.group=='balanced')&(s.control=='Zero')].iloc[0]
        b.plot([row.low*1000,row.high*1000],[j,j],lw=2.2,color=c)
        b.scatter(row.delta*1000,j,s=65,color=c,zorder=3)
        b.text(row.delta*1000,j-.19,f'{row.delta*1000:+.3f}',ha='center',color=c,fontsize=10)
    for ax in [a,b]:
        ax.set(yticks=range(4),yticklabels=labels if ax==a else [],ylim=(3.45,-.57))
        ax.tick_params(length=0,pad=6,colors=ink)
        ax.axvline(0,ls='--',color='#8295a2',lw=1)
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#a6bac4')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e5edf1')
        ax.margins(x=.16)
    a.set_xlabel('百分点，菱形为六种子均值')
    b.set_xlabel('增量 × 1,000，正值表示原分配更好')
    fig.text(.035,.05,'每个种子等权平均三套日程。互换代价按组等权，横线为逐项车辆配对 95% 区间。最后一行为额外的初始化对照。',fontsize=10,color='#465e72')
    fig.savefig(OUT/'base_rate.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':plot()
