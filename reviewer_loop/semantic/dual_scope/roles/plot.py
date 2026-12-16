"""B2 validation figure, no raw vehicle data."""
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
    navy='#16314B';gray='#506982';light='#DAE4EC';teal='#008675';blue='#3065A1'
    data=pd.read_csv(root/'scores.csv')
    detail=pd.read_csv(root/'pairs_mean.csv').set_index(['arm','condition'])
    changes=pd.read_csv(root/'changes_mean.csv').set_index(['arm','other','comparison'])
    arms=[arm for arm in ['G','L','Base','Mask','Init'] if arm in set(data.arm)]
    names=dict(G='Global 单路',L='Local 单路',Base='原双流',Mask='遮挡 Global',Init='匹配初始幅度')
    colors=dict(G=blue,L=teal,Base=navy,Mask='#84519A',Init='#B25928')
    fig=plt.figure(figsize=(12,8),facecolor='white')
    t=fig.text
    t(.056,.934,'两路合起来，风险排序和概率误差有改善吗？',size=21,color=navy,weight='bold')
    t(.057,.888,'Scania  ·  B2 开发验证  /  2,941 辆车  /  120 个运行单位内 146 辆维修',size=11,color=gray)
    t(.057,.832,'各模型单独训练',size=13,color=navy,weight='bold')
    t(.71,.832,'小圆点为各次训练，菱形和数值为均值',size=10,color=gray)
    for x,key,head in [(.21,'C120','排序 C120 ↑'),(.623,'IBS','概率误差 IBS ↓')]:
        ax=fig.add_axes([x,.54,.273,.255])
        for i,arm in enumerate(arms):
            v=data.loc[data.arm==arm,key].values
            y=len(arms)-i
            col=colors[arm]
            ax.plot([v.min(),v.max()],[y,y],lw=1.7,color=col,alpha=.55)
            ax.scatter(v,np.full(len(v),y),color=col,alpha=.65,edgecolor='white',s=48,zorder=3)
            ax.scatter(v.mean(),y,color=col,edgecolor='white',s=84,zorder=4,marker='D')
            ax.text(1.05,y,f'{v.mean():.5f}',transform=ax.get_yaxis_transform(),va='center',size=11,color=col,weight='bold')
            if key=='C120':
                ax.text(-.56,y,names[arm],transform=ax.get_yaxis_transform(),va='center',size=11,color=col)
        ax.set_title(head,loc='left',color=navy,size=11,pad=8,weight='bold')
        ax.set_ylim(.5,len(arms)+.5)
        ax.set_yticks([])
        ax.grid(axis='x',lw=.7,color=light)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=gray,labelsize=9)
        ax.xaxis.set_major_locator(mt.MaxNLocator(5))
        ax.xaxis.set_major_formatter(mt.FormatStrFormatter('%.3f'))
        ax.margins(x=.07)
    t(.057,.44,'两条单路意见相反时，双流排对了多少？',size=14,color=navy,weight='bold')
    frac=changes.loc[('L','G','same_seed'),'opposite_rank']
    t(.057,.4,f'每次训练比较 330,702 对车。两条单路给出相反排序的比例平均为 {frac:.1%}。下图按单路判断对错分组。',size=10.5,color=gray)
    for x,group,head,c in [(.21,'only_L_right','只有 Local 排对',teal),(.623,'only_G_right','只有 Global 排对',blue)]:
        ax=fig.add_axes([x,.163,.273,.16])
        dual=arms[2:]
        for i,arm in enumerate(dual):
            rate=detail.loc[(arm,group),'mean_credit']
            y=len(dual)-i
            ax.barh(y,1,color='#EBF1F5',height=.37)
            ax.barh(y,rate,color=c,height=.37)
            ax.text(1.05,y,f'{rate:.1%}',va='center',color=c,weight='bold',size=11)
            if group=='only_L_right':
                ax.text(-.56,y,names[arm],va='center',color=colors[arm],size=11)
        ax.set(xlim=(0,1),ylim=(.5,len(dual)+.5))
        ax.set_title(head,loc='left',color=c,size=11,weight='bold')
        ax.axis('off')
    t(.057,.098,'遮挡仅在训练时作用于 Global 输入。匹配幅度只调整 Local 末层初始化。两种设置均使用原双流推理。',color=gray,size=10)
    t(.057,.063,'同一批车用于选择训练轮次。车对存在重叠，分组排对率只作描述，无法单独确定某个分支的因果贡献。',color=gray,size=10)
    for ext in ('png','pdf'):
        fig.savefig(root/('comparison.'+ext),dpi=166)
    plt.close(fig)

if __name__=='__main__':draw(Path(__file__).resolve().parent/'reports')
