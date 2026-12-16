"""Exploratory B10 fixed-weight intervention with train-only coefficients."""
from contextlib import contextmanager
from unittest.mock import patch
import argparse
import numpy as np
import pandas as pd
from fit11 import HERE,B10,SEEDS,b
import predict10 as p
import score10 as s

MODES=('Stable','Reverse')
DEST=HERE/'fixed'


@contextmanager
def amplitude(enc,g,l):
    h=enc.fusion_layer.register_forward_pre_hook(lambda module,args:(args[0]*g,args[1]*l))
    try:
        yield
    finally:
        h.remove()


def gains(seed,mode):
    df=pd.read_csv(HERE/'balance.csv')
    row=df[(df.seed==seed)&(df.band=='all')].iloc[0]
    g,l=row.global_gain,row.local_gain
    if mode=='Stable':
        return g,l
    if mode=='Reverse':
        return l,g
    raise ValueError(mode)


def predict(model,seed,mode,inputs):
    with amplitude(model.base.net.rformer,*gains(seed,mode)):
        return model(*inputs)


def replay():
    out=[]
    inputs={}
    for k in b.KEYS:
        raw=b.block(k,True)
        with np.load(b.BASE/(k+'.npz')) as f:
            for name in ('id','age'):
                np.testing.assert_array_equal(raw[name],f[name])
            inputs[k]=raw['x'],f['x'],raw['valid']
    model=p.Model('Coord',SEEDS[0])
    for seed in SEEDS:
        if seed!=SEEDS[0]:
            model.load(seed)
        for key in b.KEYS:
            intact=model(*inputs[key])
            with np.load(B10/'predictions/Coord'/f'run{seed}'/(key+'.npz')) as ref:
                np.testing.assert_array_equal(intact['route'],ref['router'])
                diff=np.max(np.abs(ref['S']-intact['S']))
                assert diff<=1e-6
                for mode in MODES:
                    result=predict(model,seed,mode,inputs[key])
                    dest=DEST/'predictions'/mode/f'run{seed}'
                    dest.mkdir(exist_ok=True,parents=True)
                    path=dest/(key+'.npz')
                    if path.exists():
                        with np.load(path) as old:
                            np.testing.assert_allclose(old['S'],result['S'],atol=1e-6,rtol=0)
                            np.testing.assert_array_equal(old['router'],result['route'])
                    else:
                        np.savez(path,S=result['S'],router=result['route'],
                                 **{k:ref[k] for k in ('id','age','teacher')})
                    out.append(dict(seed=seed,schedule=key,arm=mode,n=len(ref['id']),base_max=diff,
                                    changed=int((intact['route']!=result['route']).sum()),
                                    MAD=np.abs(intact['rmst120']-result['rmst120']).mean()))
        print('Fixed',seed,flush=True)
    pd.DataFrame(out).to_csv(DEST/'replay.csv',index=False)


def score():
    data=s.cohorts()
    weights=s.grid.paired_weights(data)
    rows=[]
    samples={}
    source=s.source
    def root(arm,seed):
        return DEST if arm in MODES else source(arm,seed)
    with patch.object(s,'source',root):
        for arm in ('Coord','Times9',*MODES):
            for seed in SEEDS:
                for k,d in data.items():
                    pred=s.curves(arm,seed,k,d)
                    for band in ('all','short'):
                        point,draw=s.values(d,d['bands'][band],pred,weights[k] if k!='plan' else None)
                        rows.append(dict(arm=arm,seed=seed,schedule=k,band=band,**dict(zip(s.COLS,point))))
                        samples[k,band,arm,seed]=draw
    scores=pd.DataFrame(rows)
    avg=scores[scores.schedule!='plan'].groupby(['arm','seed','band'])[s.COLS].mean().reset_index()
    scores=pd.concat([scores,avg.assign(schedule='shift_mean')],ignore_index=True)
    scores.to_csv(DEST/'scores.csv',index=False)
    scores.groupby(s.INDEX[:-1])[s.COLS].mean().reset_index().to_csv(DEST/'means.csv',index=False)
    pts=scores.set_index(s.INDEX)[s.COLS]
    rows=[]
    for k in (*b.KEYS[1:],'shift_mean'):
        keys=[k] if k!='shift_mean' else b.KEYS[1:]
        for band in ('all','short'):
            for arm in MODES:
                for ref in ('Coord','Times9'):
                    v=np.stack([pts.loc[(k,band,arm,i)]-pts.loc[(k,band,ref,i)] for i in SEEDS])
                    boot=np.mean([samples[t,band,arm,i]-samples[t,band,ref,i] for t in keys for i in SEEDS],axis=0)
                    for j,name in enumerate(s.COLS):
                        low,high=np.quantile(boot[j],[.025,.975])
                        rows.append(dict(schedule=k,band=band,arm=arm,control=ref,metric=name,delta=v[:,j].mean(),
                                         wins=int((v[:,j]>0 if j<2 else v[:,j]<0).sum()),low=low,high=high))
    table=pd.DataFrame(rows)
    table.to_csv(DEST/'paired.csv',index=False)
    print(table[(table.metric=='C_mean120')&(table.schedule.isin(['shift1','shift_mean']))].round(5))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-only',action='store_true')
    if not parser.parse_args().score_only:
        replay()
    score()
