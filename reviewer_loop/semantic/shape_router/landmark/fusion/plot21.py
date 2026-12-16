"""Render the two inputs and the effect of intervening at their concatenation."""
from verify21 import OUT,pd,Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import FancyBboxPatch
import os

font=Path(os.environ.get('CJK_FONT','/mnt/c/Windows/Fonts/msyh.ttc'))
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
else:plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']


def plot():
    t=pd.read_csv(OUT/'fixed.csv')
    a=t[t.group=='all'].groupby('arm')['shift'].mean()
    fig,ax=plt.subplots(figsize=(11,5.9))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,110),ylim=(0,59))
    ax.axis('off')
    ink,teal,blue='#142e42','#007769','#335fa6'
    def text(x,y,s,size=11,c=ink,ha='left'):
        ax.text(x,y,s,fontsize=size,color=c,ha=ha,va='center')
    def box(x,y,w,s,c):
        ax.add_patch(FancyBboxPatch((x,y),w,6,boxstyle='round,pad=.25,rounding_size=1',fc=c+'0D',ec=c,lw=1.15))
        text(x+w/2,y+3,s,11,c,'center')
    def arrow(x,y,u,v,c):
        ax.annotate('',(u,v),(x,y),arrowprops={'arrowstyle':'->','color':c,'lw':1.4})
    text(4,55,'同一辆车的语义向量，如何进入每个时序片段？',17)
    box(4,40,22,'片段时序特征  256 维',blue)
    box(4,30,22,'整车语义向量  1024 维',teal)
    box(36,35,29,'拼接、线性投影、归一化与激活',ink)
    box(74,35,9,'相加',blue)
    box(90,35,16,'共享层和专家',ink)
    arrow(26,43,36,39,blue)
    arrow(26,33,36,37,teal)
    arrow(65,38,74,38,ink)
    arrow(83,38,90,38,ink)
    ax.plot([15,15,78.5],[46.3,49,49],c=blue,lw=1.4)
    arrow(78.5,49,78.5,41.3,blue)
    text(47,47,'原时序特征直接保留',10,blue,'center')
    text(36,31,'下方实验只改拼接处的输入，固定原专家编号和残差通路。',10)
    ax.plot([4,106],[27,27],c='#D2DFE6')
    text(4,23.4,'单车预测平均移动多少？',14)
    text(106,23.4,'六种子、三套日程  /  RMST120 绝对变化均值',10,ink,'right')
    for j,(k,label) in enumerate([('Mean','语义换成训练均值'),('Shuffle','组内打乱语义'),('NoSem','语义输入置零'),('NoTime','拼接处时序输入置零')]):
        y=18.5-4.1*j
        c=blue if k=='NoTime' else teal
        text(4,y,label,11,c)
        ax.barh(y,67*a[k],left=29,height=1.9,color=c)
        text(30+67*a[k],y,f'{a[k]:.4f}',11,c)
    text(4,2.1,'语义向量含时序查询和统计量信息。这组实验不能单独识别语言预训练的贡献。',9,'#52687A')
    fig.savefig(OUT/'fusion.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':plot()
