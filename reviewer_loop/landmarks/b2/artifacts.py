"""Summary plot for the paired C comparison, and file-level consistency checks."""
from pathlib import Path
from analyze import ROOT,SEEDS
import pandas as pd
import numpy as np
import hashlib,json,re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

def check():
    d=pd.read_csv(ROOT/'scores.csv')
    f=pd.read_csv(ROOT/'intervals.csv')
    for arm in ['S1','H120','full']:
        g=d[d.arm==arm]
        assert len(g)==3 and set(g.seed)==set(SEEDS)
        for row in f[f.arm==arm].itertuples():
            assert np.isclose(row.mean,g[row.score].mean())
    for seed in SEEDS:
        p=[ROOT/'fits'/k/f'run{seed}' for k in ['H120','full']]
        a,b=[json.loads((folder/'verified.json').read_text()) for folder in p]
        m=min(len(a['orders']),len(b['orders']))
        assert a['orders'][:m]==b['orders'][:m] and a['data_sha256']==b['data_sha256']
        s,t=[np.load(folder/'val.npz') for folder in p]
        for k in ('id','age','teacher'):
            np.testing.assert_array_equal(s[k],t[k])
    cross=pd.read_csv(ROOT/'cross/comparison.csv')
    for k,g in cross.groupby('metric'):
        v=g.groupby('arm').score.mean()
        assert np.isclose(v['B2-S1'],v.B2-v.S1)
        assert np.isclose(v.S1,d[d.arm=='S1'][k].mean())
    print('Checked matching IDs, decisions, teacher outputs, batch orders, and all paired C summaries.')
    return f,d

def plot(f,d):
    labels=['Fixed age 100   /   120-unit head','Random age   /   120-unit head','Random age   /   50-bin head']
    colors=['#5a6477','#17756c','#1554a2']
    fig,ax=plt.subplots(figsize=(10.5,4.15))
    fig.subplots_adjust(left=.31,right=.80,top=.71,bottom=.33)
    ax.set_xlim(.65,.98)
    ax.set_ylim(-.6,2.6)
    ax.set_yticks([2,1,0],labels)
    ax.xaxis.set_major_locator(MultipleLocator(.05))
    ax.tick_params(length=0,labelsize=10,pad=8)
    ax.spines[['top','bottom','left','right']].set_visible(False)
    ax.grid(axis='x',color='#e4e9ec',zorder=0)
    ax.axvline(.90,ls='--',color='#9f5518',lw=1.25)
    ax.text(.90,2.77,'0.90 goal',ha='center',fontsize=9,color='#904411')
    for i,arm in enumerate(['S1','H120','full']):
        row=f[(f.arm==arm)&(f.score=='C_mean120')].iloc[0]
        c=colors[i]
        ax.plot([row.lo,row.hi],[2-i]*2,color=c,lw=2.4,zorder=2)
        ax.scatter(row['mean'],2-i,s=72,color=c,edgecolor='white',zorder=3)
        ax.text(.984,2-i,f"{row['mean']:.4f}   [{row.lo:.3f}, {row.hi:.3f}]",va='center',fontsize=9.6,color=c)
    fig.text(.033,.884,'Scania   |   Concordance after a prospective cutoff',fontsize=16,weight='bold',color='#172d44')
    fig.text(.033,.803,'Same 120-unit target and ranking by negative restricted mean. Model training horizons differ.',fontsize=10.5,color='#344e65')
    fig.text(.033,.156,'Three initializations. Bars give 95% vehicle bootstrap intervals conditional on selected checkpoints.',fontsize=9.4,color='#425870')
    fig.text(.033,.084,'Fixed and random schedules have different validation cohorts. Both random-age models share all 2,941 vehicles.',fontsize=9.4,color='#425870')
    for ext in ['pdf','png']:fig.savefig(ROOT/('concordance.'+ext),dpi=160,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)

def manifest():
    files=[]
    for folder in [ROOT]:
        files.extend(p for p in folder.rglob('*') if p.is_file() and p.name!='manifest.sha256' and '__pycache__' not in p.parts)
    lines=[]
    for file in sorted(files):
        with file.open('rb') as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        lines.append(h.hexdigest()+'  '+str(file.relative_to(ROOT)))
    (ROOT/'manifest.sha256').write_text('\n'.join(lines)+'\n')
    print(len(lines),'files indexed')
if __name__=='__main__':
    plot(*check())
    manifest()
