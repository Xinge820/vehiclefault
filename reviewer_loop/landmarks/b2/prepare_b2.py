"""Determine endpoints using training support only, then prepare scheduled prefixes."""
import sys, json, hashlib, argparse
from pathlib import Path
from itertools import groupby
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import schedule as sm
import build_inputs

def interval(x,y):
    fourth=x.sort_values(['vehicle_id','time_step']).groupby('vehicle_id').cumcount().eq(3)
    ordered=x.sort_values(['vehicle_id','time_step'])
    t4=ordered.loc[fourth].set_index('vehicle_id').time_step.reindex(y.index)
    out=[]
    for age in range(10,401,10):
        active=y.Y>age
        good=active & (t4<=age)
        n=int(good.sum())
        beyond=int((good & (y.Y>age+120)).sum())
        known=int((good & y.event.eq(1)&(y.Y<=age+120)).sum())
        cnts=x.loc[x.time_step<=age].groupby('vehicle_id').size().reindex(y.index[good])
        out.append(dict(age=age,active=int(active.sum()),eligible=n,median_n=cnts.median(),events120=known,
                        history_rate=n/active.sum(),retention=n/len(y),support120=beyond/n,
                        ok=n>=.90*active.sum() and n>=.50*len(y) and beyond>=.25*n))
    table=pd.DataFrame(out)
    runs=[list(g) for ok,g in groupby(out,key=lambda d:d['ok']) if ok]
    best=max(runs,key=len)
    return best[0]['age'],best[-1]['age'],table

def draw(ids,lo,hi):
    def age(vid):
        rng=np.random.default_rng([sm.SEED,int(vid)])
        return int(rng.integers(5*lo,5*hi+1))/5
    return pd.Series([age(i) for i in sorted(ids)],index=pd.Index(sorted(ids),name='vehicle_id'),name='age')

def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    y,s=sm.split()
    y=y.loc[sorted(s.train|s.selection_val)]
    rows=[]
    for block in pd.read_csv(sm.DATA/'train_operational_readouts.csv',usecols=['vehicle_id','time_step'],chunksize=100000):
        rows.append(block[block.vehicle_id.isin(y.index)])
    x=pd.concat(rows,ignore_index=True)
    assert not x.duplicated(['vehicle_id','time_step']).any()
    lo,hi,t=interval(x.loc[x.vehicle_id.isin(s.train)],y.loc[sorted(s.train)])
    t.to_csv(folder/'training_support.csv',index=False)
    print('Training-supported range',lo,hi)
    print(t[t.age.isin([lo-10,lo,100,hi,hi+10])].to_string(index=False))
    (folder/'bounds.json').write_text(json.dumps(dict(lo=lo,hi=hi,seed=sm.SEED),indent=2))
    counts=[]
    for part,roster in [('train',s.train),('val',s.selection_val)]:
        ages=draw(roster,lo,hi)
        a,v=sm.label(ages,x,y)
        assert not set(v.index)&s.survival_test
        assert ((v.U>0)&(v['last']<=v.age)).all()
        a[['age','status']].to_csv(folder/f'scheduled_{part}_schedule.csv')
        v.to_csv(folder/f'scheduled_{part}_labels.csv')
        print(part,sm.cohort_rows(a,v))
        counts.append(dict(part=part,**sm.cohort_rows(a,v)))
    pd.DataFrame(counts).to_csv(folder/'cohorts.csv',index=False)

def features(folder):
    args=json.loads((folder/'bounds.json').read_text())
    assert args['seed']==sm.SEED
    build_inputs.planned=lambda ids,mode:draw(ids,args['lo'],args['hi'])
    build_inputs.build(folder)
    (folder/'random_development.npz').rename(folder/'development.npz')
    print('Training data SHA256',hashlib.sha256((folder/'development.npz').read_bytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--features-only',action='store_true')
    a=p.parse_args()
    if not a.features_only: prepare(a.folder)
    features(a.folder)
