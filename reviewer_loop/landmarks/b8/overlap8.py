"""Separate movement on shared ordered pairs from the change in comparable pairs."""
import numpy as np
import pandas as pd
from report8 import HERE,KEYS,SEEDS,grid


def credits(arm,key,ids):
    d=grid.get(key)
    u,e=d['u'],d['event']
    early,comparable=grid.a.matrices(u,e)
    i,j=np.where(comparable)
    i=early[i]
    ranks=np.searchsorted(ids,d['id']).astype(np.int64)
    codes=ranks[i]*len(ids)+ranks[j]
    def read(name,seed):
        with np.load(HERE/'predictions'/name/f'run{seed}'/(key+'.npz')) as f:
            np.testing.assert_array_equal(f['id'],d['id'])
            np.testing.assert_array_equal(f['age'],d['age'])
            mu=grid.a.areas(f['S'],grid.a.END)[1]
        return (mu[i]<mu[j])+.5*(mu[i]==mu[j])
    diff=np.mean([read(arm,s)-read('TimesNet7',s) for s in SEEDS],axis=0)
    assert len(np.unique(codes))==len(codes)
    return codes,diff


def run(dest):
    ids=np.unique(np.concatenate([grid.get(k)['id'] for k in KEYS]))
    paired=pd.read_csv(dest/'paired.csv')
    rows=[]
    for arm in ['Clock','Start']:
        truth=paired[(paired.arm==arm)&(paired.control=='TimesNet7')&
                     (paired.metric=='C_mean120')].set_index('schedule').delta
        p,x=credits(arm,'plan',ids)
        np.testing.assert_allclose(x.mean(),truth.plan)
        for key in KEYS[1:]:
            q,y=credits(arm,key,ids)
            np.testing.assert_allclose(y.mean(),truth[key])
            shared,i,j=np.intersect1d(p,q,assume_unique=True,return_indices=True)
            n=len(shared)
            assert 0<n<min(len(p),len(q))
            a=x[i].mean()
            b=y[j].mean()
            # Common mass is the smaller of the two fractions. Allocate the
            # remaining change, including unequal denominators, to composition.
            common=min(n/len(p),n/len(q))*(b-a)
            delta=y.mean()-x.mean()
            rows.append(dict(arm=arm,schedule=key,plan_pairs=len(p),other_pairs=len(q),shared=n,
                             plan_common=a,other_common=b,
                             plan_only=(x.sum()-a*n)/(len(p)-n),other_only=(y.sum()-b*n)/(len(q)-n),
                             delta_gap=delta,shared_change=common,composition=delta-common))
    table=pd.DataFrame(rows)
    table.to_csv(dest/'overlap.csv',index=False)
    print(table.groupby('arm').mean(numeric_only=True).T)


if __name__=='__main__':
    run(HERE/'reports')
