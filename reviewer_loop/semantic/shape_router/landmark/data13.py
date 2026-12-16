"""Build shape inputs using only pre-inspection readouts. No event table required."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import pandas as pd
import joblib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
LAND=ROOT/'reviewer_loop/landmarks'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(LAND/'b6'),str(LAND/'b10')]
from reviewer_loop.semantic.shape_router.history import history,ShapeTeacher,HIST_GROUPS,COUNTER_COLS
from data_b6 import TRAIN,KEYS,block,check
CACHE=HERE/'inputs'
CSV=ROOT/'datasets/scania/train_operational_readouts.csv'
COLS=['vehicle_id','time_step',*sum(HIST_GROUPS.values(),[]),*COUNTER_COLS]


def digest(*arrays):
    h=hashlib.sha256()
    for v in arrays:
        v=np.ascontiguousarray(v)
        h.update(str((v.shape,v.dtype)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def read_prefixes(ages):
    def keep(x):
        bound=x.vehicle_id.map(ages)
        return x.loc[x.time_step<=bound].copy()
    return pd.concat([keep(chunk) for chunk in pd.read_csv(CSV,usecols=COLS,chunksize=50000)],ignore_index=True)


def run():
    check()
    rosters={k:block(k) for k in TRAIN+KEYS}
    ages=pd.concat([pd.Series(r['age'],index=r['id']) for r in rosters.values()],axis=1).max(axis=1)
    data=read_prefixes(ages)
    CACHE.mkdir(exist_ok=True)
    records=[]
    for k,d in rosters.items():
        # history() applies the individual cutoff again before sorting and summarizing.
        h=history(data,d['id'],d['age'])
        expected=block(k,True)['valid'].sum(1)
        np.testing.assert_array_equal(np.rint(np.expm1(h.base[:,2])),expected)
        if k=='train0':
            teacher=ShapeTeacher().fit(h)
            path=CACHE/'teacher.joblib'
            if not path.exists():
                joblib.dump(teacher,path)
            saved=joblib.load(path)
        for mode in ['parts','score']:
            ctx,y=teacher.transform(h,mode)
            for a,b in zip((ctx,y),saved.transform(h,mode)):
                np.testing.assert_array_equal(a,b)
            assert np.isfinite(ctx).all() and not ctx[~h.valid,:-1].any()
            path=CACHE/f'{mode}_{k}.npz'
            if path.exists():
                with np.load(path) as f:
                    for field,value in [('id',h.ids),('age',h.age),('x',ctx),('y',y)]:
                        np.testing.assert_array_equal(f[field],value)
            else:
                np.savez(path,id=h.ids,age=h.age,x=ctx,y=y)
            records.append(dict(schedule=k,mode=mode,n=len(y),fallback=int((~h.valid).sum()),
                                E0=int((y==0).sum()),E1=int((y==1).sum()),E2=int((y==2).sum()),
                                digest=digest(h.ids,h.age,ctx,y)))
        print(k,records[-1],flush=True)
    pd.DataFrame(records).to_csv(HERE/'inputs.csv',index=False)


if __name__=='__main__':
    run()
