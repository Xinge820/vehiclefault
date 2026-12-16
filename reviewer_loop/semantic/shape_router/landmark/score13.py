"""Paired evaluation under the B10 protocol. New targets checked against E12, not B10."""
import sys
import numpy as np
import pandas as pd
from data13 import HERE,LAND,CACHE,KEYS
from fit13 import SEEDS,FIRST,fit10,stamp,b
import score10 as s
from unittest.mock import patch
sys.path.insert(0,str(LAND/'b12'))
import score12 as prior

OUT=HERE/'reports'
MAIN=['Coord','Times9','Parts']
PAIRS=[('Parts','Times9'),('Parts','Coord'),('Parts','Other')]


def pred(name,i,k,d):
    if name in ('Times9','Coord'):
        return s.curves(name,i,k,d)
    with np.load(HERE/'predictions'/name/f'run{i}'/(k+'.npz')) as f:
        np.testing.assert_array_equal(f['id'],d['id'])
        np.testing.assert_array_equal(f['age'],d['age'])
        with np.load(CACHE/f'parts_{k}.npz') as ref:
            np.testing.assert_array_equal(f['teacher'],ref['y'])
        _,mu,S=s.a.areas(f['S'],s.a.END)
    ibs=s.a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2,s.a.END,axis=1)/108
    return -mu,1-S[:,-1],ibs


def verify(arm,i):
    ref=fit10.record('Coord',i)
    m=b.dual.record(HERE/'models'/arm/f'run{i}')
    assert m['config']==stamp(arm) and m['arm']==arm and m['seed']==i
    assert m['shared']==ref['initial'] and m['init']==ref['init'] and m['sha']==ref['sha']
    assert m['params']==ref['params']+2560 and m['regression_weight']==ref['regression_weight']
    if arm=='Other':
        alt=b.dual.record(HERE/'models/Parts'/f'run{i}')
        assert alt['initial']==m['initial'] and alt['config']['cache']==m['config']['cache']
    n=min(len(m['orders']),len(ref['orders']))
    assert n>=6 and m['orders'][:n]==ref['orders'][:n]
    assert m['best']==max(m['history']) and m['epoch']==1+np.argmax(m['history'])
    assert m['replay_max']<=1e-6
    return dict(arm=arm,seed=i,common=n,epoch=m['epoch'],epochs=len(m['orders']),
                params=m['params'],plan_C120=m['best'],shared=m['shared'],initial=m['initial'],
                replay=m['replay_max'])


def intervals(df,boots,include_other):
    ref=df.set_index(s.INDEX)
    rows,primary=[],[]
    rng=np.random.default_rng(8134)
    for cohort,seeds in [('all',SEEDS),('original',FIRST),('additional',fit10.NEW)]:
        n=len(seeds)
        freq=rng.multinomial(n,np.full(n,1/n),size=1000)/n
        for key in ['shift_mean',*KEYS[1:]]:
            group=KEYS[1:] if key=='shift_mean' else [key]
            for band in ['all','middle']:
                for arm,control in PAIRS:
                    if control=='Other' and (not include_other or cohort!='original'):
                        continue
                    for metric in s.COLS:
                        delta=np.array([ref.loc[(key,band,arm,i),metric]-
                                        ref.loc[(key,band,control,i),metric] for i in seeds])
                        draws=np.stack([np.mean([boots[k,band,arm,i,metric]-
                                                 boots[k,band,control,i,metric] for k in group],axis=0)
                                        for i in seeds])
                        stats,fixed=prior.interval(delta,draws,freq)
                        wins=(delta>0 if metric in s.COLS[:2] else delta<0).sum()
                        row=dict(cohort=cohort,band=band,schedule=key,arm=arm,control=control,
                                 metric=metric,seeds=n,wins=wins,**stats)
                        rows.append(row)
                        if cohort=='all' and key=='shift_mean' and metric==s.COLS[0]:
                            primary.append((row,fixed))
    prior.simultaneous(primary)
    return pd.DataFrame(rows)


def run(include_other=True):
    data=s.cohorts()
    meta=pd.DataFrame([verify('Parts',i) for i in SEEDS]+
                      ([verify('Other',i) for i in FIRST] if include_other else []))
    with patch.object(prior,'read',pred):
        scores,cross,boots=prior.collect(data,MAIN,SEEDS)
        if include_other:
            t,u,extra=prior.collect(data,['Other'],FIRST)
            scores=pd.concat([scores,t],ignore_index=True)
            cross=pd.concat([cross,u],ignore_index=True)
            boots.update(extra)
    ix=scores.set_index(s.INDEX)
    for m in meta.itertuples():
        np.testing.assert_allclose(ix.loc[('plan','all',m.arm,m.seed),'C120'],m.plan_C120,atol=1e-10,rtol=0)
    previous=pd.read_csv(LAND/'b10/reports/scores.csv')
    previous=previous[previous.arm.isin(['Coord','Times9'])].set_index(s.INDEX)
    np.testing.assert_allclose(ix.loc[previous.index,s.COLS],previous[s.COLS],atol=1e-10,rtol=0)
    comp=intervals(scores,boots,include_other)
    summary=scores.groupby(s.INDEX[:-1])[s.COLS]
    folder=OUT if include_other else HERE/'primary'
    folder.mkdir(exist_ok=True)
    for name,frame in [('scores',scores),('verified',meta),('paired',comp),('cross',cross),
                       ('means',summary.mean().reset_index()),('sd',summary.std().reset_index())]:
        frame.to_csv(folder/(name+'.csv'),index=False)
    print(comp.dropna(subset=['sim_low']).round(6).to_string(index=False))


if __name__=='__main__':
    run('--primary' not in sys.argv)
