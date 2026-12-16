"""Plot the pilot's marginal and paired C-index uncertainty."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm, pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter
import numpy as np
HERE=Path(__file__).resolve().parent
m=pd.read_csv(HERE/'metrics.csv').sort_values('C120',ascending=False)
p=pd.read_csv(HERE/'paired.csv')
p.index=p.contrast.str.split(' - ').str[-1]
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():
    fm.fontManager.addfont(font)
    plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10})
ink='#17314C'
green='#007B68'
muted='#506881'
fig,ax=plt.subplots(1,2,figsize=(13.4,5.9),gridspec_kw={'width_ratios':[1.24,1]})
fig.subplots_adjust(left=.132,right=.968,wspace=.22,bottom=.21,top=.735)
fig.text(.03,.91,'Scania  |  在运行时间 100 预测未来 120 个单位内的维修风险',fontsize=18,color=ink,weight='bold')
fig.text(.03,.85,'单次划分的探索性验证    /    3,455 辆车    /    186 次窗口内维修    /    1,000 次按车辆配对重采样',fontsize=11,color=muted)
labels={'MinusLast':'末次时间取负','KM':'Kaplan–Meier','TimeCox':'仅时间 Cox','Proposed':'主模型','CoxPH':'Cox PH'}
for j,a in enumerate(ax):
    a.set_title(['风险排序  C-index','主模型减去各对照的 C-index'][j],loc='left',pad=11,color=ink,fontsize=12,weight='bold')
    a.set_ylim(len(m)-.5,-.5)
    a.set_xlim(*[(.385,.93),(-.11,.49)][j])
    a.set_xticks([np.arange(.4,.86,.1),np.arange(-.1,.41,.1)][j])
    a.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    a.set_yticks(range(len(m)),[labels.get(n,n) for n in m.model] if j==0 else ['']*len(m))
    a.tick_params(length=0,pad=9,colors=ink)
    a.spines[:].set_visible(False)
    a.axvline([.5,0][j],ls='--',color='#7F93A5',lw=1)
    for i,n in enumerate(m.model):
        if i%2==0: a.axhspan(i-.48,i+.48,color='#F3F6F9',zorder=-1)
        if j==1 and n=='Proposed':
            a.text(.0,i,'参照',va='center',ha='left',color=muted,backgroundcolor='white')
            continue
        r=m.iloc[i] if j==0 else p.loc[n]
        x,lo,hi=(r.C120,r.C_low,r.C_high) if j==0 else (r.delta_C,r.low,r.high)
        c=green if (j==0 and n=='Proposed') or (j==1 and lo>0) else ink
        a.plot([lo,hi],[i,i],lw=2.2,color=c,solid_capstyle='round')
        a.scatter(x,i,s=46,color=c,zorder=3,edgecolors='white',linewidth=.65)
        a.text(hi+.014,i,format(x,'.3f' if j==0 else '+.3f'),va='center',color=c,fontsize=10)
fig.text(.03,.066,'线段为固定预测下的 95% 自助法区间。右图跨过零表示差值方向尚不确定。区间未计入重新训练和选轮的不确定性。',color=muted,fontsize=10)
fig.savefig(HERE/'comparison.png',dpi=170,facecolor='white')

