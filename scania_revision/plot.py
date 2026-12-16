"""Exploratory validation summary. Run after summarize.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from train import HERE, PILOT

def plot(root):
    font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10})
    navy='#18334B'
    muted='#526B7C'
    teal='#007766'
    gold='#D89A3E'
    colors=[navy,teal,gold]
    n=np.load(PILOT/'development.npz')['val_timing'][:,0].astype(int)
    preds=[np.load(root/'run42'/f'{k}.npz')['router'] for k in ['V1','V2']]
    frame=pd.read_csv(root/'initializations.csv')
    means=frame.groupby('model').C120.mean()
    fig=plt.figure(figsize=(12.5,7.2),facecolor='white')
    fig.text(.055,.92,'Scania  |  固定时点预测与专家路由核查',color=navy,fontsize=19,weight='bold')
    fig.text(.055,.865,'运行时间 100 时预测后续 120 个单位内的维修    /    3,455 辆验证车    /    186 次窗口内维修',color=muted,fontsize=11)
    fig.text(.055,.775,'风险排序在不同初始化下的表现',color=navy,weight='bold',fontsize=13)
    fig.text(.055,.733,'点表示单次验证结果，数字为三次 C-index 均值',color=muted)
    ax=fig.add_axes([.135,.32,.31,.34])
    labels=['V2','TimesNet','LSTM']
    ticks=[42,1,2]
    markers=['o','s','^']
    left=frame.C120.min()-.009
    right=frame.C120.max()+.012
    for i,model in enumerate(labels):
        ax.axhline(i,color='#E1E9EB',lw=1)
        sub=frame[frame.model==model].set_index('seed')
        for j,seed in enumerate(ticks):
            ax.scatter(sub.loc[seed,'C120'],i+(j-1)*.16,color=colors[j],marker=markers[j],s=62,
                       label=f'种子 {seed}' if i==0 else None,zorder=3)
        ax.text(1.02,i,format(means[model],'.4f'),color=navy,va='center',transform=ax.get_yaxis_transform(),weight='bold')
    ax.set_xlim(left,right)
    ax.set_ylim(2.5,-.5)
    ax.set_yticks(range(3),labels)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%.3f'))
    ax.tick_params(length=0,pad=7,colors=navy)
    ax.spines[:].set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,frameon=False,handletextpad=.3,columnspacing=1)
    fig.text(.57,.775,'有无填充与专家选择',color=navy,weight='bold',fontsize=13)
    fig.text(.57,.733,'种子 42，每行表示该组的全部车辆，数字为辆数',color=muted)
    ax=fig.add_axes([.665,.32,.29,.34])
    rows=[(0,n<32),(0,n==32),(1,n<32),(1,n==32)]
    for j,(v,mask) in enumerate(rows):
        counts=np.bincount(preds[v][mask],minlength=3)
        base=0
        pos=j+.3*(j>=2)
        for k,count in enumerate(counts):
            width=count/mask.sum()
            ax.barh(pos,width,left=base,height=.6,color=colors[k],label=f'专家 {k}' if j==0 else None)
            if width>.082:
                ax.text(base+.5*width,pos,f'{count:,}',ha='center',va='center',color='white' if k!=2 else navy,fontsize=9)
            elif count:
                ax.text(base+.5*width,pos-.46,str(count),ha='center',va='center',color=navy,fontsize=9)
            base+=width
    ax.set_yticks([0,1,2.3,3.3],['V1  需填充','V1  无填充','V2  需填充','V2  无填充'])
    ax.set_xticks([0,.5,1],['0%','50%','100%'])
    ax.set_xlim(0,1)
    ax.set_ylim(4.,-.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7,colors=navy)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,frameon=False,handlelength=1,columnspacing=1)
    fig.text(.055,.084,'同一验证集用于选择训练轮次。三次初始化只反映训练波动，未评估保留测试车辆。',color=muted,fontsize=10)
    fig.text(.055,.044,'专家编号表示被模型选中的分支。分组依据来自历史读数，尚不能将编号解释为真实物理退化阶段。',color=muted,fontsize=10)
    fig.savefig(root/'validation.png',dpi=155)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    plot(p.parse_args().root)

