"""How much of a cross-length difference can a constant within-band score shift explain?
No shifts used for prediction, parameter choice or candidate evaluation.
"""
import argparse
import numpy as np
import pandas as pd
from context12 import HERE,KEYS,SEEDS,s,read,conditional


def run(previous,norm):
    rows,levels=[],[]
    arms=('Stable','Reverse') if previous else ('Norm',) if norm else ('Smooth',)
    for k,d in s.cohorts().items():
        for seed in SEEDS:
            base=read('Coord',seed,k,d)[0]
            n,ref=conditional(d,base)
            for arm in arms:
                x=read(arm,seed,k,d)[0]
                shifted=base.copy()
                for name in ('short','middle','long'):
                    valid=d['bands'][name]
                    delta=(x-base)[valid]
                    shifted[valid]+=delta.mean()
                    levels.append(dict(schedule=k,seed=seed,arm=arm,band=name,n=len(delta),
                                       change=delta.mean(),sd=delta.std(ddof=1)))
                _,real=conditional(d,x)
                _,proxy=conditional(d,shifted)
                np.testing.assert_allclose(proxy[[0,4,8]],ref[[0,4,8]],rtol=0,atol=1e-12)
                for j in (3,4,5):
                    rows.append(dict(schedule=k,seed=seed,arm=arm,other=('short','middle','long')[j-3],
                                     pairs=n[j],total=real[j]-ref[j],level_only=proxy[j]-ref[j],
                                     remainder=real[j]-proxy[j]))
    folder=HERE/('before' if previous else 'norm' if norm else 'reports')
    folder.mkdir(exist_ok=True)
    levels=pd.DataFrame(levels)
    changes=pd.DataFrame(rows)
    levels.to_csv(folder/'levels.csv',index=False)
    changes.to_csv(folder/'level_effect.csv',index=False)
    print(levels[levels.schedule!='plan'].groupby(['arm','band'])[['change','sd']].mean().round(5))
    print(changes[changes.schedule!='plan'].groupby(['arm','other'])[['total','level_only','remainder']].mean().round(5))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--previous',action='store_true')
    p.add_argument('--norm',action='store_true')
    args=p.parse_args()
    run(args.previous,args.norm)
