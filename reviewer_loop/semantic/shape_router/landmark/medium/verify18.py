"""Public aggregate verification with NumPy and pandas only."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
KEY=['seed','schedule']
SCORES=['C_mean120','C120','IBS','event_RMSE']


def same(a,b):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=1e-10,equal_nan=False)


def verify(folder,n):
    def read(name):return pd.read_csv(folder/(name+'.csv'))
    c=read('cross')
    counts=read('pairs')
    assert len(c)==18*n and not c.duplicated(KEY+['arm']).any()
    assert c.seed.nunique()==6 and c.schedule.nunique()==3
    p=counts.pivot(index=KEY,columns='subset',values='pairs')
    same(p.cross,p.mid_first+p.long_first)
    same(p.cross,p.age_near+p.age_far)
    ix=c.set_index(KEY+['arm'])
    weights=p.loc[c.set_index(KEY).index]
    for a,b in [('mid_first','long_first'),('age_near','age_far')]:
        same(c.cross.values*weights.cross.values,c[a].values*weights[a].values+c[b].values*weights[b].values)
    scores=read('scores')
    assert len(scores)==54*n and not scores.duplicated(KEY+['arm','group']).any()
    old=ROOT.parent/'retention'/'reports'

    ref=pd.read_csv(ROOT.parent/'length/reports/scores.csv')
    ref=ref[ref.arm.isin(['Anchor','Times9','Near'])]
    cols=KEY+['group','arm']
    same(scores.set_index(cols).loc[ref.set_index(cols).index,SCORES],ref[SCORES])
    same(p.mid_first,p.lower_first+p.upper_first)
    same(c.mid_first.values*weights.mid_first.values,
         c.lower_first.values*weights.lower_first.values+c.upper_first.values*weights.upper_first.values)
    same(scores[scores.group=='long'].set_index(KEY+['arm']).loc[ix.index,'C_mean120'],c.within_l)
    d=pd.read_csv(old/'length.csv')
    d=d[(d.earlier_band*d.comparison_band)==2].groupby(KEY)[['net','pairs']].sum()
    same(d.pairs,p.cross)
    vals=c.pivot(index=KEY,columns='arm',values='cross')
    same(vals.Anchor-vals.Times9,d.net/d.pairs)
    mean=scores.groupby(['group','arm','seed'])[SCORES].mean()
    cm=c.groupby(['arm','seed']).mean(numeric_only=True)
    paired=read('paired')
    for row in paired.itertuples():
        def get(arm):
            if row.metric in SCORES:return mean.loc[(row.group,arm),row.metric].values
            return cm.loc[arm,row.metric].values
        a,b=get(row.arm),get(row.control)
        v=a-b
        same([a.mean(),b.mean(),v.mean(),v.std(ddof=1)],[row.model,row.baseline,row.delta,row.sd])
        assert row.wins==(v<0 if row.metric in ('IBS','event_RMSE') else v>0).sum()
        assert row.low<=row.high and row.joint_low<=row.joint_high and 0<row.draws<=1000
    q=paired.dropna(subset=['main3_p'])
    assert len(q)==3 and set(q.control)=={'Times9','Anchor','Near'}
    same(q.main3_low+q.main3_high,2*q.delta)
    tr=read('train')

    if folder==OUT:
        assert len(tr)==96
        same(tr['mean'],0)
    else:
        assert len(tr)==6*(n-3)
        if folder.name=='fold':
            same(tr[['mid','long']],0)
        else:
            same(tr['gradient' if folder.name=='reverse' else 'logit_max'],0)
    at=pd.read_csv(OUT/'attribution.csv')
    for key in ['cross','mid_first','long_first']:
        a=at[(at.metric==key)&at.arm.isin(c.arm)]
        assert len(a)==18*(n-2)
        same(a.total,a.scale+a.medium_order+a.long_order)
        def pull(col):
            return ix.loc[a.set_index(KEY+[col]).index,key].values
        same(a.total,pull('arm')-pull('control'))
    diag=read_global('diagnosis')
    same(diag[diag.split=='history'].impact.sum(),(cm.loc['Anchor','mid_first']-cm.loc['Times9','mid_first']).mean())
    assert diag[diag.split=='all'].pairs.iloc[0]==p.mid_first.sum()


def read_global(name):
    return pd.read_csv(OUT/(name+'.csv'))


if __name__=='__main__':
    for file in ROOT.glob('*.sha256'):
        for line in file.read_text().splitlines():
            sha,name=line.split()
            assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==sha
    verify(OUT,7)
    verify(OUT/'reverse',6)
    verify(OUT/'strata',5)
    verify(OUT/'fold',6)
    r=pd.read_csv(OUT/'replay.csv')
    assert len(r)==24 and not r.duplicated(KEY).any() and r.route_changes.eq(0).all()
    assert r.curve_max.max()<1e-6 and r.rmst_max.max()<1.2e-4
    print('B18 six-seed scores, cross-length credits, paired contrasts and replay verified.')
