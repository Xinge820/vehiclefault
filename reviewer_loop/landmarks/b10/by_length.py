"""Separate score changes on short vehicle pairs with and without partial patches."""
import pandas as pd
import numpy as np
from score10 import HERE, ARMS, SEEDS, a, b, curves, cohorts


def run():
    data = cohorts()
    rows = []
    for k,d in data.items():
        short = d['bands']['short']
        n = d['n'][short]
        ix,pairs = a.matrices(d['u'][short],d['event'][short])
        i,j = np.nonzero(pairs)
        i = ix[i]
        partial = (n%4!=0)
        count = partial[i].astype(int)+partial[j].astype(int)
        for seed in SEEDS:
            for arm in ARMS:
                r = curves(arm,seed,k,d)[0][short]
                score = (r[i]>r[j])+.5*(r[i]==r[j])
                for c in [0,1,2]:
                    group = count==c
                    rows.append(dict(schedule=k,seed=seed,arm=arm,partial_count=c,
                                     n_pairs=int(group.sum()),early_vehicles=len(np.unique(i[group])),
                                     C=score[group].mean() if group.any() else np.nan,
                                     contribution=score[group].sum()/len(i)))
    out = pd.DataFrame(rows)
    ix = ['schedule','arm','seed']
    chk = out.groupby(ix).contribution.sum()
    raw = pd.read_csv(HERE/'reports/scores.csv').query('band=="short"').set_index(ix)
    np.testing.assert_allclose(chk,raw.loc[chk.index,'C_mean120'],rtol=0,atol=1e-10)
    out.to_csv(HERE/'reports/partial.csv',index=False)
    mean = out[out.schedule!='plan'].groupby(['partial_count','arm']).contribution.mean().unstack()
    print(mean.assign(vs_Dual9=mean.Coord-mean.Dual9,vs_Times9=mean.Coord-mean.Times9))


if __name__=='__main__':
    run()
