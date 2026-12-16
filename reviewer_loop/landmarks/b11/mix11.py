"""Descriptive stress test. Reallocate existing schedule records within each car.
No fitting, no rescheduling of training, no independent replicates of model performance.
"""
import argparse
import numpy as np
import pandas as pd
from report11 import HERE,s,KEYS,SEEDS,read

N=500


def allocation(ids,schedule,n=N):
    _,ix=np.unique(ids,return_inverse=True)
    offset=np.random.default_rng(20261216).integers(0,3,(n,ix.max()+1),dtype=np.int8)
    offset=np.vstack([np.zeros((1,offset.shape[1]),dtype=np.int8),offset])
    return (schedule[None,:]+offset[:,ix])%3


def simulate(ids,schedule,u,event,risk):
    early,pairs=s.a.matrices(u,event)
    pairs&=ids[early,None]!=ids[None,:]
    # Score the same choice of observations for all seeds and both methods.
    margin=np.zeros_like(pairs,dtype='f')
    for dual,times in zip(*risk):
        margin+=s.a.credit(dual,early,pairs)-s.a.credit(times,early,pairs)
    margin/=len(risk[0])
    assignment=allocation(ids,schedule)
    draws=[]
    for k in range(3):
        m=(assignment==k).astype('f')
        counts=((m@pairs.T.astype('f'))*m[:,early]).sum(1,dtype='d')
        num=((m@margin.T)*m[:,early]).sum(1,dtype='d')
        assert counts.min()>0
        draws.append(num/counts)
    return np.stack(draws,axis=1)


def run(after):
    folder=HERE/('after' if after else 'audit')
    arms=('Dual11','Times11') if after else ('Coord','Times9')
    data=s.cohorts()
    rows=[]
    for band in ['all','short']:
        def combine(fn):
            return np.concatenate([fn(k,data[k])[data[k]['bands'][band]] for k in KEYS[1:]])
        ids,u,event=[combine(lambda k,d:d[name]) for name in ('id','u','event')]
        schedule=combine(lambda k,d:np.full(len(d['id']),KEYS.index(k)-1,dtype=np.int8))
        risk=np.array([[combine(lambda k,d:read(arm,i,k,d)[0]) for i in SEEDS] for arm in arms])
        v=simulate(ids,schedule,u,event,risk)
        ref=pd.read_csv(folder/('gap.csv' if band=='all' else 'short.csv')).set_index('schedule')
        np.testing.assert_allclose(v[0],ref.loc[list(KEYS[1:]),'delta'],atol=2e-7,rtol=0)
        for metric,x in [('minimum',v.min(1)),('range',np.ptp(v,axis=1)),
                         ('worst_minus_others',(3*v.min(1)-v.sum(1))/2),('mean',v.mean(1))]:
            q=np.quantile(x[1:],[.025,.5,.975])
            rows.append(dict(band=band,metric=metric,original=x[0],q025=q[0],median=q[1],q975=q[2],
                             at_least_as_extreme=int(((x[1:]>=x[0]) if metric=='range'
                                                      else (x[1:]<=x[0])).sum()),draws=N))
    table=pd.DataFrame(rows)
    print(table.round(5).to_string(index=False))
    table.to_csv(folder/'mix.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--after',action='store_true')
    run(p.parse_args().after)
