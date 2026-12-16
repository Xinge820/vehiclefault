"""Track the shift-1 high-loss stratum as the same first-event cars and pairs."""
import argparse
import numpy as np
import pandas as pd
from report11 import HERE,KEYS,read,s,SEEDS


def pairs(d,ids,arms,k):
    i,p=s.a.matrices(d['u'],d['event'])
    r,j=np.where(p)
    a=i[r]
    rank=np.searchsorted(ids,d['id'])
    ix=rank[a]*len(ids)+rank[j]
    scores=[]
    for arm in arms:
        votes=[]
        for seed in SEEDS:
            risk=read(arm,seed,k,d)[0]
            votes.append((risk[a]>risk[j])+.5*(risk[a]==risk[j]))
        scores.append(np.mean(votes,axis=0))
    return ix,scores[0]-scores[1]


def run(after):
    data=s.cohorts()
    d=data['shift1']
    arms=('Dual11','Times11') if after else ('Coord','Times9')
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    focal=(d['age']<135.2)&d['bands']['middle']&d['hits']&(d['u']>80)
    first=d['id'][focal]
    p,gap=pairs(d,ids,arms,'shift1')
    p_mask=np.isin(ids[p//len(ids)],first)
    p,gap=p[p_mask],gap[p_mask]
    rows=[]
    for k in KEYS:
        x=data[k]
        q,new=pairs(x,ids,arms,k)
        _,l,r=np.intersect1d(p,q,assume_unique=True,return_indices=True)
        if not len(l):
            continue
        ix=q[r]//len(ids)
        before=np.bincount(ix,weights=gap[l],minlength=len(ids))
        now=np.bincount(ix,weights=new[r],minlength=len(ids))
        positions=np.unique(ix)
        j=pd.Index(x['id']).get_indexer(ids[positions])
        assert min(j)>=0 and x['hits'][j].all()
        rows.append(dict(schedule=k,still_eligible=int(np.isin(x['id'],first).sum()),
                         shared_first=len(j),pairs=len(l),age_avg=x['age'][j].mean(),
                         lead_avg=x['u'][j].mean(),history_avg=x['n'][j].mean(),
                         before=gap[l].mean(),now=new[r].mean(),improved=int((now>before).sum()),
                         positive=int((now>0).sum()),negative=int((now<0).sum())))
    df=pd.DataFrame(rows)
    folder=HERE/('after' if after else 'audit')
    print(df.round(5).to_string(index=False))
    df.to_csv(folder/'follow.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--after',action='store_true')
    run(p.parse_args().after)
