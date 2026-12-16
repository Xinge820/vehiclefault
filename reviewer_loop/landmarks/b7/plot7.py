"""Plot method changes and paired contrasts from public B7 summaries."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent


def draw(root):
    d = pd.read_csv(root/'means.csv')
    a = d[d.schedule=='shift_mean'].set_index('arm')
    p = pd.read_csv(root/'matched.csv')
    fig,axs = plt.subplots(2,3,figsize=(12,6.6),gridspec_kw={'height_ratios':[1.15,1]})
    fig.subplots_adjust(left=.182,right=.964,bottom=.15,top=.82,hspace=.81,wspace=.29)
    blue,teal,ink,gray = '#3763a0','#077865','#182f46','#546a80'
    fig.text(.035,.925,'Scania  /  Changes in both models',size=17,weight='bold',color=ink)
    fig.text(.035,.868,'Three shifted inspection schedules, averaged over paired seeds. Open dots show B5. Solid dots show B7.',size=11,color=gray)
    for j,(metric,title,sgn,dec) in enumerate([('C_mean120','C-index  ↑',1,4),('IBS','IBS  ↓',-1,5),
                                               ('event_RMSE','Repair RMSE  ↓',-1,2)]):
        ax = axs[0,j]
        for i,(old,new,label,color) in enumerate([('Combined','Dual7','SGS-MoE',teal),('TimesNet','TimesNet7','TimesNet',blue)]):
            left,right = a.loc[old,metric],a.loc[new,metric]
            y = 1-i
            ax.plot([left,right],[y,y],lw=2.5,color=color)
            ax.scatter([left,right],[y,y],s=75,facecolor=['white',color],edgecolor=color,lw=2,zorder=4)
            for value,off in [(left,-.32),(right,.21)]:
                ax.text(value,y+off,f'{value:.{dec}f}',ha='center',color=color,size=9)
            if j==0:
                ax.text(-.05,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),color=color,weight='bold')
        ax.set_ylim(-.51,1.55)
        ax.set_title(title,size=11,color=ink,weight='bold')
        ax.margins(x=.23)
        ax = axs[1,j]
        ax.axvline(0,color=gray,lw=1,ls='--')
        for i,(key,label) in enumerate([('plan','Selection'),('shift_mean','Shifted mean')]):
            row = p[(p.metric==metric)&(p.schedule==key)].iloc[0]
            y = 1-i
            ax.plot([sgn*row.sim_low,sgn*row.sim_high],[y,y],color='#9aaec2',lw=2,solid_capstyle='round')
            ax.plot([sgn*row.low,sgn*row.high],[y,y],color=ink,lw=4,solid_capstyle='round')
            ax.scatter(sgn*row.delta,y,s=64,color=teal,edgecolor='white',zorder=4)
            if j==0:
                ax.text(-.05,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),color=ink)
        ax.set_ylim(-.55,1.55)
        ax.margins(x=.10)
        for aa in axs[:,j]:
            aa.spines[['top','left','right']].set_visible(False)
            aa.spines['bottom'].set_color('#c1ccd5')
            aa.xaxis.set_major_locator(MaxNLocator(4))
            aa.set_yticks([])
            aa.tick_params(axis='x',colors=gray,labelsize=9,length=0,pad=6)
    fig.text(.035,.466,'B7 paired differences   /   Positive values favor SGS-MoE',weight='bold',size=12,color=ink)
    fig.text(.035,.052,'Dark bars show pointwise 95% intervals. Light bars show simultaneous intervals across eight tests. RMSE includes only observed repairs within 120 units.',size=9,color=gray)
    fig.savefig(root/'contrast.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    draw(HERE/'reports')
