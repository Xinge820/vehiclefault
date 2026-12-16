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

    ref=pd.read_csv(ROOT.parent/'medium/reports/scores.csv')
    ref=ref[ref.arm.isin(['Anchor','Times9'])]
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
    q=paired.dropna(subset=['main7_p'])
    assert len(q)==7 and set(q.control)=={'Times9','Anchor','Plain','Slow'}
    same(q.main7_low+q.main7_high,2*q.delta)
    audit=read('audit')
    assert len(audit)==54*n and not audit.duplicated(KEY+['arm','group']).any()
    for band,col in [('medium','within_m'),('long','within_l')]:
        tab=audit[audit.group==band].set_index(KEY+['arm']).loc[ix.index]
        same(tab.C,ix[col])
        if band=='long':
            ref=scores[scores.group==band].set_index(KEY+['arm']).loc[ix.index]
            same(tab.RMSE,ref.event_RMSE)
            same(tab.IBS,ref.IBS)
    gp=audit.groupby(['group','arm','seed'])[['C','IBS','RMSE']].mean()
    for row in read('audit_paired').itertuples():
        x=gp.loc[(row.group,row.arm),row.metric].values
        y=gp.loc[(row.group,row.control),row.metric].values
        same((x-y).mean(),row.delta)
        assert row.wins==((x>y) if row.metric=='C' else (x<y)).sum()
        assert 0<row.draws<=1000 and row.low<=row.high

    v=read('verified')
    assert len(v)==18 and v.steps.eq(64).all() and v.replay.max()<1e-6
    assert v.groupby('seed')[['sha','initial','source','weight']].nunique().eq(1).all().all()
    assert v.groupby('seed').orders.nunique().eq(1).all()
    assert v.groupby('seed').final.nunique().eq(3).all()
    u=read('updates')
    assert len(u)==144
    freeze=(u.arm=='Frozen')&(u.layer=='MLP')
    assert freeze.sum()==6 and u[freeze].delta.eq(0).all() and u[~freeze].delta.gt(0).all()
    assert u.groupby(['seed','arm']).n.sum().eq(6378385).all()
    for arm,rate in [('Slow',1e-6),('Frozen',0.)]:
        same(v[v.arm==arm].mlp_lr,rate)
    g=read('gradient')
    assert len(g)==18*64*5 and g.partition_error.count()==18*8*5
    assert g.partition_error.max()<.05
    assert g.guard.min()>-1.e-4
    assert not g.duplicated(['arm','seed','step','layer']).any()
    summary=read('blocks').set_index(['seed','arm','layer']).sort_index()
    for col in ['cos_rest','conflict','before','after','long_conflict','relative','cos01','cos02','cos12']:
        same(summary[col],g.groupby(['seed','arm','layer'])[col].mean())
    r=read('routes')
    dispatch=read('dispatch')
    keys=['seed','arm','schedule','expert']
    assert len(r)==18*4*9
    for col in ['from_anchor','from_teacher']:
        same(r.groupby(keys)[col].sum(),dispatch.set_index(keys).sort_index().n)
    assert r[(r.arm=='Anchor')&(r.expert!=r.reference)].from_anchor.sum()==0


def paths(folder,n,comparisons):
    cols=KEY+['arm','group']
    current=pd.read_csv(folder/'scores.csv')
    t=pd.read_csv(folder/'paths.csv')
    keys=['stage','mode','group',*KEY]
    assert len(t)==18*3*n*6 and not t.duplicated(keys).any()
    same(t[t['mode']=='Base']['shift'],0)
    audit=pd.read_csv(folder/'audit.csv')
    for group in ['all','medium','long','E1']:
        data=audit if group=='medium' else current
        vals=['C','IBS','RMSE'] if group=='medium' else ['C_mean120','IBS','event_RMSE']
        d=t[(t.group==group)&(t['mode']=='Full')].rename(columns={'stage':'arm'}).set_index(cols)
        same(d[['C','IBS','RMSE']],data.set_index(cols).loc[d.index,vals])
    gp=t.groupby(['group','stage','mode','seed'])[['C','IBS','RMSE','NLL']].mean()
    paired=pd.read_csv(folder/'paths_paired.csv')
    assert len(paired)==6*4*comparisons
    for row in paired.itertuples():
        x=gp.loc[(row.group,row.stage,row.mode),row.metric].values
        y=gp.loc[(row.group,row.ref,row.control),row.metric].values
        same((x-y).mean(),row.delta)
        assert ((x>y) if row.metric=='C' else (x<y)).sum()==row.wins
        assert 0<row.draws<=1000 and row.high>=row.low
    common=pd.read_csv(folder/'common.csv')
    assert len(common)==54*n and common.fraction.between(0,1).all()
    same(common.total,common.shared+common.specific)
    same(common.fraction,common.shared/common.total)


def check_center():
    folder=OUT/'center'
    read=lambda name:pd.read_csv(folder/(name+'.csv'))
    v=read('verified').set_index('seed').sort_index()
    assert len(v)==6 and v.steps.eq(64).all() and v.replay.max()<1e-6
    baseline=pd.read_csv(OUT/'verified.csv')
    plain=baseline[baseline.arm=='Plain'].set_index('seed').sort_index()
    assert v.anchor.equals(plain.initial) and v.orders.equals(plain.orders)
    assert (v.initial!=v.anchor).all()
    q=read('initial')
    assert len(q)==18 and q.map_error.max()<1e-6 and q.mean_map.max()<1e-6
    before=read('rounding')
    assert len(before)==54 and before.changed.between(0,1).all()
    same(before.total,before.shared+before.specific)
    for group,data in before.groupby('group'):
        data=data.set_index(KEY)
        if group=='all':
            same(data.mean_time,q.set_index(KEY).loc[data.index,'mean_time'])
        r=read('paths')
        ref=r[(r.stage=='Anchor')&(r['mode']=='Full')&(r.group==group)]
        same(data.anchor,ref.set_index(KEY).loc[data.index,'C'])
        if group!='all':
            init=pd.read_csv(OUT/'forced.csv')
            actual=init[(init.stage=='Init')&(init.group==group)].set_index(KEY)
            same(data.initial,actual.loc[data.index,'actual_C'])
    u=read('updates')
    assert len(u)==48 and u.delta.gt(0).all()
    assert u.groupby('seed').n.sum().eq(6378385).all()
    paths(folder,3,15)
    data=read('scores')
    summary=data.groupby(['arm','group','seed'])[SCORES].mean()
    cross=read('cross').groupby(['arm','seed']).mean(numeric_only=True)
    paired=read('paired')
    for row in paired.itertuples():
        def get(a):
            if row.metric in SCORES:return summary.loc[(a,row.group),row.metric].values
            return cross.loc[a,row.metric].values
        x,y=get(row.arm),get(row.control)
        same([x.mean(),y.mean(),(x-y).mean()],[row.model,row.baseline,row.delta])
    q=paired.dropna(subset=['main3_p'])
    assert len(q)==3
    same(q.main3_low+q.main3_high,2*q.delta)


def check_specialty():
    t=pd.read_csv(OUT/'forced.csv')
    assert len(t)==18*6*5 and not t.duplicated(KEY+['stage','group']).any()
    assert (t.matched<=t.n).all()
    t['penalty']=np.where(t.group=='E2',-1,1)*(t.nll2-t.nll1)
    gp=t.groupby(['stage','group','seed']).penalty.mean()
    def get(stage,g):
        if g=='balanced':return .5*(get(stage,'E1')+get(stage,'E2'))
        return gp.loc[(stage,g)].values
    for row in pd.read_csv(OUT/'specialty.csv').itertuples():
        diff=get(row.stage,row.group)
        if row.control!='Zero':diff=diff-get(row.control,row.group)
        same(diff.mean(),row.delta)
        assert (diff>0).sum()==row.wins
    for folder,models in [(OUT,['Anchor','Plain','Slow','Frozen']),(OUT/'center',['Center'])]:
        values=pd.read_csv(folder/'paths.csv')
        values=values[(values['mode']=='Full')&values.stage.isin(models)]
        cols=KEY+['stage','group']
        q=t[t.stage.isin(models)].set_index(cols)
        same(q.actual_C,values.set_index(cols).loc[q.index,'C'])


if __name__=='__main__':
    import sys
    for p in ROOT.glob('*.sha256'):
        for line in p.read_text().splitlines():
            sha,name=line.split()
            assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==sha
    verify(OUT,5)
    paths(OUT,4,24)
    scores=pd.read_csv(OUT/'scores.csv')
    ref=pd.read_csv(ROOT.parent/'joint/reports/scores.csv')
    cols=KEY+['arm','group']
    target=ref[ref.arm=='Plain'].set_index(cols)
    same(scores.set_index(cols).loc[target.index,SCORES],target[SCORES])
    swap=pd.read_csv(OUT/'swap.csv')
    same(swap.delta,swap['swap']-swap.initial)
    gp=swap.groupby(['group','mode','seed']).delta.mean()
    for row in pd.read_csv(OUT/'swap_paired.csv').itertuples():
        x=gp.loc[(row.group,row.mode)]
        same(x.mean(),row.delta)
        assert (x>0).sum()==row.wins
    if '--rates-only' not in sys.argv:
        check_center()
        check_specialty()
    print('B25 shared MLP and paired residual tables verified.')
