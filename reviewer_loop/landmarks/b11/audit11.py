"""Paired decomposition of shifted schedule gaps. No fitting or test vehicles."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
B10=HERE.parent/'b10'
sys.path.insert(0,str(B10))
from score10 import curves, SEEDS, b, a, cohorts, grid

KEYS = b.KEYS


def across(key,d,ids,reader):
    i,pairs=a.matrices(d['u'],d['event'])
    r,j=np.where(pairs)
    first=i[r]
    rank=np.searchsorted(ids,d['id'])
    pair=rank[first]*len(ids)+rank[j]
    scores=[]
    for arm in reader:
        credit=[]
        for seed in SEEDS:
            risk=reader[arm](seed,key,d)
            credit.append((risk[first]>risk[j])+.5*(risk[first]==risk[j]))
        scores.append(np.asarray(credit))
    scores=np.array(scores)
    return dict(pair=pair,first=first,second=j,early=i,
                credit=scores.mean(1),gap=scores[0]-scores[1],rank=rank)


def group_rows(key,d,z):
    i,j=z['first'],z['second']
    age,n,u=d['age'],d['n'],d['u']
    with np.load(b.BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(f['id'],d['id'])
    x=b.block(key,True)['x']
    stamp=np.expm1(x[np.arange(len(n)),n-1,0]).round(2)
    lag=(age-stamp).round(2)
    # B4 shift1 has wrapped from plan iff age is below 97.6.
    bands=np.searchsorted([97.6,135.2,172.6],age,side='right')
    count=np.searchsorted([12,24],n)
    groups=dict(age=bands[i],age_pair=bands[i]*4+bands[j],length=count[i],
                length_pair=count[i]*3+count[j],lead=np.searchsorted([40,80],u[i]),
                lag=np.searchsorted([3,12],lag[i]),partial=(n[i]%4!=0).astype(int),
                age_order=np.sign(age[i]-age[j]))
    rows=[]
    for name,group in groups.items():
        for level in np.unique(group):
            m=group==level
            v=z['credit'][:,m].mean(axis=1)
            rows.append(dict(schedule=key,variable=name,group=int(level),repairs=len(np.unique(i[m])),
                             pairs=m.sum(),share=m.mean(),ours=v[0],times=v[1],
                             delta=v[0]-v[1],contribution=(v[0]-v[1])*m.mean()))
    return rows


def common(left,right,l,r,ids):
    p,q=l['pair'],r['pair']
    shared,i,j=np.intersect1d(p,q,assume_unique=True,return_indices=True)
    x,y=l['gap'].mean(0),r['gap'].mean(0)
    weight=min(len(i)/len(p),len(j)/len(q))
    change=weight*(y[j].mean()-x[i].mean())
    unique=np.setdiff1d(p,q,assume_unique=True)
    # First repair stays in-window across both schedules, even if its opponents change.
    has_peer=np.isin(p//len(ids),np.unique(q//len(ids)))
    def avg(a,b):
        return (a.sum()-a[b].sum())/(len(a)-len(b)) if len(a)>len(b) else np.nan
    assert len(unique)==len(p)-len(shared)
    return dict(left=left,right=right,common_pairs=len(i),left_pairs=len(p),right_pairs=len(q),
                common_early=len(np.unique(shared//len(ids))),left_early=len(l['early']),right_early=len(r['early']),
                left_all=x.mean(),right_all=y.mean(),left_shared=x[i].mean(),right_shared=y[j].mean(),
                left_only=avg(x,i),right_only=avg(y,j),shared_change=change,
                composition=y.mean()-x.mean()-change,left_same_early=x[has_peer].mean(),
                left_new_early=x[~has_peer].mean() if not has_peer.all() else np.nan)


def gap_ci(data,z,ids):
    w=a.weights(len(ids))
    rows=[]
    draws={}
    for key in KEYS:
        t=z[key]
        n=len(t['early'])
        pos=np.searchsorted(t['early'],t['first'])
        m=len(t['rank'])
        mat=np.zeros((n,m),dtype='f')
        mat[pos,t['second']]=1
        u=w[:,t['rank']].copy()
        def boot(v):
            return ((u@v.T)*u[:,t['early']]).sum(1,dtype='d')
        den=boot(mat)
        mat[pos,t['second']]=t['gap'].mean(0)
        draws[key]=boot(mat)/den
    for k in [*KEYS,'shift23','shift_mean']:
        group=KEYS[2:] if k=='shift23' else KEYS[1:] if k=='shift_mean' else [k]
        v=np.mean([z[g]['gap'].mean(1) for g in group],axis=0)
        samples=np.mean([draws[g] for g in group],axis=0)
        lo,hi=np.quantile(samples,[.025,.975])
        rows.append(dict(schedule=k,delta=v.mean(),low=lo,high=hi,wins=(v>0).sum(),
                         **{f'seed_{s}':x for s,x in zip(SEEDS,v)}))
        if k=='shift23':
            diff=z['shift1']['gap'].mean(1)-v
            lo,hi=np.quantile(draws['shift1']-samples,[.025,.975])
            rows.append(dict(schedule='shift1_minus_23',delta=diff.mean(),low=lo,high=hi,
                             wins=(diff>0).sum(),**{f'seed_{s}':x for s,x in zip(SEEDS,diff)}))
    return pd.DataFrame(rows)


def run(folder,reader):
    data=cohorts()
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    z={k:across(k,d,ids,reader) for k,d in data.items()}
    groups=pd.DataFrame([row for k in KEYS for row in group_rows(k,data[k],z[k])])
    common_rows=pd.DataFrame([common('shift1',k,z['shift1'],z[k],ids) for k in ['plan','shift2','shift3']])
    pairs=gap_ci(data,z,ids)
    folder.mkdir(exist_ok=True)
    groups.to_csv(folder/'groups.csv',index=False)
    common_rows.to_csv(folder/'common.csv',index=False)
    pairs.to_csv(folder/'gap.csv',index=False)
    print(pairs.round(5).to_string(index=False))
    print(common_rows.T.round(5))
    print(groups[groups.variable.isin(['age','length','lead','partial','lag'])].pivot(
          index=['variable','group'],columns='schedule',values='contribution').round(5))


if __name__=='__main__':
    run(HERE/'audit',{arm:lambda s,k,d,arm=arm:curves(arm,s,k,d)[0] for arm in ['Coord','Times9']})
