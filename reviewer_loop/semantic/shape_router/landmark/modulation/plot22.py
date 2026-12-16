"""Compare predictive sensitivity and retraining gains."""
from verify22 import OUT,pd,Path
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
    df=pd.read_csv(OUT/'fixed.csv')
    f=df[(df.group=='all')&(df.arm=='Shuffle')].groupby('candidate').changed.mean()
    paired=pd.read_csv(OUT/'paired.csv')
    arms=['FiLM','Gate']
    ink='#142e42'
    colors=['#186e83','#96501e']
    fig,(left,right)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1.45]})
    fig.subplots_adjust(left=.10,right=.96,top=.73,bottom=.21,wspace=.63)
    fig.text(.035,.90,'交换语义向量会改变多少排序？联合训练后，排序是否更准？',fontsize=16,color=ink)
    fig.text(.035,.817,'固定模型，按专家和历史长度组内交换',color=ink,fontsize=12)
    fig.text(.47,.817,'相对同预算普通续训的 C 差值与逐项 95% 区间',color=ink,fontsize=12)
    for i,a in enumerate(arms):
        value=f[a]*100
        y=1-i
        left.barh(y,value,color=colors[i],height=.39)
        left.text(value+.02*f.max()*100,y,f'{value:.2f}%',va='center',color=ink)
    left.set(yticks=[1,0],yticklabels=arms,xlim=(0,135*f.max()),ylim=(-.5,1.5),
             xlabel='可比车对排序得分变化的比例（%）')
    right.axvline(0,color='#8295a2',ls='--',lw=1)
    for y,(label,g,metric) in enumerate([('E1 长历史','long','C_mean120'),
                                          ('E1 中历史','E1','within_m'),('全体','all','C_mean120')]):
        for i,a in enumerate(arms):
            row=paired[(paired.arm==a)&(paired.control=='Plain')&(paired.group==g)&(paired.metric==metric)].iloc[0]
            right.errorbar(100*row.delta,y+.105-.21*i,
                xerr=np.array([[row.delta-row.low],[row.high-row.delta]])*100,
                color=colors[i],fmt='o' if i==0 else 's',capsize=4,lw=1.8,label=a if y==0 else None)
    right.set(yticks=[0,1,2],yticklabels=['E1 长历史','E1 中历史','全体'],ylim=(-.5,2.45),
              xlabel='C 差值（百分点），向右表示改善')
    for ax in [left,right]:
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#afbfca')
        ax.tick_params(length=0,pad=7,colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2eaef')
    fig.text(.035,.034,'Scania 开发集  /  六个种子、三套平移日程等权平均  /  右图按车辆配对重抽 1,000 次，E1 分组固定为 B16 派发',fontsize=10,color='#4b6378')
    fig.savefig(OUT/'modulation.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':plot()
