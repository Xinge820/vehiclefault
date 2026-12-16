"""Seed-paired change chart, desktop WSL fonts, no raw records."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

def draw(root):
    for f in ('msyh.ttc','msyhbd.ttc'):
        fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+f)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42})
    arms=['L','A','LA','D']
    labels=['仅局部统计','仅注意力正则','局部统计 + 注意力','分支 Dropout']
    seeds=[42,1,2]
    colors=['#3e80bb','#b86a26','#258171']
    navy='#1a3049'; note='#425970'
    df=pd.read_csv(root/'scores.csv').set_index(['arm','seed']).sort_index()
    assert len(df)==15 and df.index.is_unique
    fig=plt.figure(figsize=(12.3,6.8),facecolor='white')
    def txt(x,y,s,size=11,color=navy,heavy=False,ha='left'):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if heavy else 'normal',ha=ha)
    txt(.045,.915,'Global 与 Local 的配合对预测有何影响？',21,heavy=True)
    txt(.045,.857,'Scania B2    /    2,941 辆选择验证车    /    146 次窗内维修    /    每种改动均与同种子的原版比较',11,note)
    for j,s in enumerate(seeds):
        txt(.047+.134*j,.787,'●  种子 '+str(s),11,colors[j])
    txt(.45,.787,'◆  三个种子的平均变化',11)
    txt(.948,.787,'向右代表改善',11,note,ha='right')
    for col,(metric,direction,title) in enumerate([('C120',1,'风险排序  ·  C120 提高值'),('IBS',-1,'概率误差  ·  IBS 降低值')]):
        x=.198+col*.406
        txt(x,.692,title,13,heavy=True)
        ax=fig.add_axes([x,.238,.287,.412])
        limit=0.
        for j,arm in enumerate(arms):
            y=3-j
            values=direction*(df.loc[arm,metric].reindex(seeds)-df.loc['Base',metric].reindex(seeds)).to_numpy()
            limit=max(limit,abs(values).max())
            for k,v in enumerate(values):
                ax.scatter([v],[y+.18-.18*k],color=colors[k],s=32,zorder=3)
            diff=values.mean()
            ax.scatter([diff],[y],s=62,c=navy,marker='D',edgecolor='white',linewidth=.8,zorder=4)
            ax.text(1.03,y,f'{diff:+.6f}',transform=ax.get_yaxis_transform(),
                    color=navy,va='center',fontsize=10,fontweight='bold')
        ax.set_xlim(-limit*1.14,limit*1.14)
        ax.axvspan(0,limit*1.14,color='#ebf6f1')
        ax.axvline(0,color='#8194a8',ls='--',lw=1)
        ax.set_yticks([3,2,1,0],labels if col==0 else ['']*4)
        for sep in [.5,1.5,2.5]: ax.axhline(sep,color='#ccd9e0',lw=.7)
        ax.set_ylim(-.5,3.5)
        ax.xaxis.set_major_locator(mt.MaxNLocator(4))
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        ax.tick_params(axis='both',length=0,pad=9,labelsize=10,colors=note)
        for sp in ax.spines.values(): sp.set_visible(False)
    txt(.045,.111,'局部统计限制在当前 4 条记录内。注意力正则将注意力权重的丢弃率从 10% 提至 20%。',10,note)
    txt(.045,.063,'分支 Dropout 仅在训练中按车辆以 10% 概率关闭 Global。所有组均保留原双流架构。图中变化仅反映开发比较。',10,note)
    for ext in ['pdf','png']:
        fig.savefig(root/f'comparison.{ext}',dpi=150)

if __name__=='__main__': draw(Path(__file__).resolve().parent/'reports')
