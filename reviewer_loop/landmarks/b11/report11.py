"""Matched development metrics and prespecified four-contrast simultaneous bands."""
from unittest.mock import patch
import numpy as np
import pandas as pd

from fit11 import HERE,B10,NAMES,ARMS,SEEDS,fit10,b,verify,old
import score10 as s
import audit11,explain11,short11

KEYS=b.KEYS
ALL=(*ARMS,*NAMES.values())
DEST=HERE/'reports'
TARGETS=('shift1','shift_mean')
CONTRASTS={
    ('Dual11','Times11'):(0,0,1,-1),
    ('Dual11','Coord'):(-1,0,1,0),
    ('Dual11','Times9'):(0,-1,1,0),
    ('Times11','Times9'):(0,-1,0,1),
    ('Coord','Times9'):(1,-1,0,0),
    ('gap11','gap10'):(-1,1,1,-1),
}


def read(name,seed,k,d):
    if name in ARMS:
        return s.curves(name,seed,k,d)
    arm=ALL[ALL.index(name)-2]
    with patch.object(s,'source',lambda a,i:HERE):
        return s.curves(arm,seed,k,d)


def metadata():
    out=[]
    for seed in SEEDS:
        for arm in ARMS:
            verify(arm,seed)
            ref=old(arm,seed)
            m=b.dual.record(HERE/'models'/arm/f'run{seed}')
            assert m['best']==max(m['history'])
            assert 6<=len(m['history'])==len(m['orders'])<=12
            out.append(dict(arm=NAMES[arm],seed=seed,epoch=m['epoch'],epochs=len(m['orders']),
                            plan_C120=m['best'],replay=m['replay_max'],params=m['params'],
                            batches_checked=min(len(m['orders']),len(ref['orders'])),
                            reference_hash='initial' in ref,initial=m['initial']))
    return pd.DataFrame(out)


def evaluate(data):
    w=s.grid.paired_weights(data)
    scores,draws={},{}
    for name in ALL:
        for seed in SEEDS:
            for k,d in data.items():
                pred=read(name,seed,k,d)
                for band,use in d['bands'].items():
                    ix=(k,band,name,seed)
                    weights=w[k] if k!='plan' and band in ('all','short') else None
                    scores[ix],samples=s.values(d,use,pred,weights)
                    if samples is not None:
                        draws[ix]=samples
            for band in s.BANDS:
                for store in (scores,draws):
                    keys=[(k,band,name,seed) for k in KEYS[1:]]
                    if keys[0] in store:
                        store['shift_mean',band,name,seed]=np.mean([store[key] for key in keys],axis=0)
        print('Scored',name,flush=True)
    frame=pd.DataFrame.from_dict(scores,orient='index',columns=s.COLS)
    frame.index=pd.MultiIndex.from_tuples(frame.index,names=s.INDEX)
    ref=pd.read_csv(B10/'reports/scores.csv')
    ref=ref[ref.arm.isin(ARMS)].set_index(s.INDEX)[s.COLS]
    np.testing.assert_allclose(frame.loc[ref.index],ref,atol=1e-10,rtol=0)
    return frame.reset_index(),scores,draws


def contrasts(scores,draws):
    n=next(iter(draws.values())).shape[-1]
    rng=np.random.default_rng(8134)
    rows,primary=[],[]
    for cohort,seeds in [('all',SEEDS),('original',fit10.FIRST),('additional',fit10.NEW)]:
        size=len(seeds)
        freq=rng.multinomial(size,np.full(size,1/size),size=n)/size
        for k in (*KEYS[1:],'shift_mean'):
            for band in ('all','short'):
                def array(table):
                    return np.stack([[table[k,band,name,i] for i in seeds] for name in ALL])
                point,samples=array(scores),array(draws)
                for (arm,control),weights in CONTRASTS.items():
                    dif=np.einsum('a,aij->ij',weights,point)
                    boot=np.einsum('a,aijd->ijd',weights,samples)
                    for j,metric in enumerate(s.COLS):
                        v=dif[:,j]
                        fixed=boot[:,j].mean(0)
                        joint=np.einsum('di,id->d',freq,boot[:,j])
                        low,high=np.quantile(fixed,[.025,.975])
                        jl,jh=np.quantile(joint,[.025,.975])
                        row=dict(schedule=k,band=band,cohort=cohort,arm=arm,control=control,
                                 metric=metric,delta=v.mean(),sd=v.std(ddof=1),low=low,high=high,
                                 joint_low=jl,joint_high=jh,wins=int((v>0 if j<2 else v<0).sum()),seeds=size)
                        rows.append(row)
                        if (cohort==band=='all' and j==0 and k in TARGETS
                                and arm=='Dual11' and control in ('Times11','Coord')):
                            primary.append((row,fixed))
    assert len(primary)==4
    x=np.stack([v for r,v in primary])
    point=np.array([r['delta'] for r,v in primary])
    sd=x.std(1,ddof=1)
    z=(np.abs(x-point[:,None])/sd[:,None]).max(0)
    q=np.quantile(z,.95)
    for (r,_),se in zip(primary,sd):
        r.update(sim_low=r['delta']-q*se,sim_high=r['delta']+q*se,
                 p_family=(1+(z>=abs(r['delta']/se)).sum())/(n+1))
    return pd.DataFrame(rows)


def run():
    meta=metadata()
    frame,scores,draws=evaluate(s.cohorts())
    for r in meta.itertuples():
        np.testing.assert_allclose(scores['plan','all',r.arm,r.seed][1],r.plan_C120,atol=1e-10,rtol=0)
    paired=contrasts(scores,draws)
    summary=frame.groupby(s.INDEX[:-1])[s.COLS]
    DEST.mkdir(exist_ok=True)
    for name,t in [('scores',frame),('means',summary.mean().reset_index()),('sd',summary.std().reset_index()),
                   ('paired',paired),('verified',meta)]:
        t.to_csv(DEST/(name+'.csv'),index=False)
    print(paired.dropna(subset=['sim_low']).round(6).to_string(index=False))
    readers={name:lambda i,k,d,name=name:read(name,i,k,d)[0] for name in NAMES.values()}
    for module in (audit11,explain11,short11):
        module.run(HERE/'after',readers)


if __name__=='__main__':
    run()
