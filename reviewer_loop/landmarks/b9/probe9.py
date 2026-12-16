"""Vehicle-grouped training folds. Assess raw cumulative bins and observation cadence."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b8'))
import signal8 as probe
from features import HIST_GROUPS,DATA,KEY,TIME
from data7 import TRAIN,block

COLS=sum(HIST_GROUPS.values(),[])


def select(raw,ages):
    frame=raw.loc[raw[TIME]<=raw[KEY].map(ages)].sort_values([KEY,TIME])
    if frame.duplicated([KEY,TIME]).any():
        raise ValueError('Duplicate readout')
    return frame


def last(raw,ages):
    x=select(raw,ages)
    g=x.groupby(KEY)
    row=g.tail(1).set_index(KEY).loc[ages.index]
    stamps=row[TIME].to_numpy()
    assert np.all(stamps<=ages.to_numpy())
    bins=row[COLS].fillna(0.).clip(lower=0.).to_numpy(dtype='d')
    shares=[]
    for cols in HIST_GROUPS.values():
        v=bins[:,[COLS.index(c) for c in cols]]
        shares.append(np.sqrt(v/np.maximum(1.,v.sum(1,keepdims=True))))
    gap=g[TIME].diff()
    df=pd.DataFrame(dict(last=stamps,first=g[TIME].first(),count=g.size(),
                         mean=gap.groupby(x[KEY]).mean(),sd=gap.groupby(x[KEY]).std(),
                         maxgap=gap.groupby(x[KEY]).max()),index=ages.index)
    dt=ages.to_numpy()-stamps
    cadence=np.c_[np.log1p(df.to_numpy()),np.log1p(dt/(.2+df['mean'].to_numpy()))]
    return np.hstack(shares),np.log1p(bins),np.log1p(bins/stamps.clip(1.)[:,None]),(bins>0).astype(float),cadence


def run():
    roster=[]
    for k in TRAIN:
        d=block(k)
        roster.append(pd.Series(d['age'],index=d['id']))
    limits=pd.concat(roster,axis=1).max(axis=1)
    chunks=[]
    for raw in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=[KEY,TIME,*COLS],chunksize=50000):
        chunks.append(raw.loc[raw[TIME]<=raw[KEY].map(limits)].copy())
    history=pd.concat(chunks,ignore_index=True)
    del chunks
    print('Training vehicles',len(limits),'observations',len(history),flush=True)
    features=[last(history,ages) for ages in roster]
    del history
    share,lev,rate,present,clock=map(np.vstack,zip(*features))
    base,stats=zip(*(probe.summaries(k) for k in TRAIN))
    ids,u,event=[np.concatenate([d[k] for d in base]) for k in ['id','u','event']]
    mean,end=map(np.vstack,list(zip(*stats))[:2])
    x=np.c_[mean,end]
    out=dict(B8=x,cadence=np.c_[x,clock],share=np.c_[x,share],
             levels=np.c_[x,lev],rates=np.c_[x,rate],active=np.c_[x,present])
    assert all(np.isfinite(v).all() for v in out.values())
    probe.compare(out,u,event,ids,[len(d['id']) for d in base],HERE/'probe.csv')


if __name__=='__main__':
    run()
