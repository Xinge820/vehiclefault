"""Paired vehicle intervals and seed variation of the proposed adjustments."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
ROOT=Path(__file__).resolve().parent

def plot():
    for font in ['msyh.ttc','msyhbd.ttc']:
        fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+font)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42})
    df=pd.read_csv(ROOT/'reports/paired.csv')
    df=df[df.control=='Base'].set_index(['arm','metric'])
    navy='#16314B';gray='#4F667C';positive='#007867';negative='#B35422'
    names={'Init':'整体放大 Local','Center':'只放大 Local 的变化','Center_O':'保留均值 + 统一偏置','Center_R':'保留均值 + 分区间偏置'}
    fig=plt.figure(figsize=(13.3,6.4),facecolor='white')
    fig.text(.043,.90,'双流调整后，哪些指标有改善？',color=navy,fontsize=21,weight='bold')
    fig.text(.045,.839,'Scania  B2    /    2,941 辆开发验证车    /    三个种子    /    原双流为零点，向右表示改善',color=gray,fontsize=11)
    for j,(key,head,sign,digits) in enumerate([('C120','风险排序提高值',1,4),('IBS','IBS 降低值',-1,5),('RMSE','时间 RMSE 降低值',-1,2)]):
        ax=fig.add_axes([.233+j*.254,.278,.212,.438])
        dat=df.loc[[(name,key) for name in names]]
        lim=np.abs(dat[['lo','hi','delta_42','delta_1','delta_2']].values).max()*1.11
        ax.set(xlim=(-lim,lim),ylim=(.45,4.65))
        ax.set_title(head,weight='bold',color=navy,fontsize=12,pad=12)
        ax.axvspan(0,lim,facecolor='#F0F8F5')
        ax.axvline(0,color='#708496',lw=1)
        for i,(name,txt) in enumerate(names.items()):
            y=4-i
            row=df.loc[name,key]
            avg=sign*row.delta
            color=positive if avg>0 else negative
            ax.plot(sign*row[['lo','hi']],[y,y],color=color,lw=2.5)
            ax.scatter(avg,y,color=color,edgecolor='white',marker='D',s=62,zorder=5)
            ax.scatter(sign*row[['delta_42','delta_1','delta_2']],[y-.16]*3,color=gray,alpha=.64,s=18,zorder=4)
            ax.text(avg,y+.155,f'{avg:+.{digits}f}',ha='center',color=color,fontsize=10,weight='bold')
            if j==0:ax.text(-1.87*lim,y,txt,color=navy,fontsize=11,va='center')
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(colors=gray,length=0,labelsize=9,pad=5)
        ax.xaxis.set_major_locator(mt.MaxNLocator(4))
    fig.text(.045,.147,'菱形表示平均变化，横线为同车配对重抽的 95% 区间，灰点表示三个种子。区间跨零时，改善方向仍有不确定性。',color=gray,fontsize=10.5)
    fig.text(.045,.086,'两种偏置调整都只用训练车，保持与原版相同的训练集平均截尾预测时间。时间误差仅针对窗内观测到维修的 146 辆车。',color=gray,fontsize=10.5)
    for ext in ('pdf','png'):
        fig.savefig(ROOT/'reports'/('paired.'+ext),dpi=140)
    plt.close(fig)
if __name__=='__main__':plot()
