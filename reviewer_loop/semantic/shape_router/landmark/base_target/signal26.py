"""Training-only descriptive decomposition by exact observed record count."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'


def describe(n,u,event,y,age):
    # Same comparable pairs as C_mean120. This is the OOF score, not the final model.
    pairs=correct=ties=within=wc=0
    for j in np.where(event & (u<=120))[0]:
        p=u>u[j]
        score=(y[j]>y[p])+.5*(y[j]==y[p])
        same=n[p]==n[j]
        pairs+=len(score)
        correct+=score.sum()
        within+=same.sum()
        wc+=score[same].sum()
        ties+=(y[j]==y[p]).sum()
    def share(x):
        group=np.unique(x,return_inverse=True)[1]
        mean=np.bincount(group,weights=y)/np.bincount(group)
        return mean[group].var()/y.var()
    return dict(n=len(y),events=(event&(u<=120)).sum(),pairs=pairs,ties=ties,C=correct/pairs,
                same_count_pairs=within,same_count_C=wc/within,count_share=share(n),
                age12_share=share(age//12))


def run():
    with np.load(ROOT.parent/'e12/views.npz') as v,np.load(ROOT.parent/'e0/auxiliary.npz') as u:
        ids=v['id']
        np.testing.assert_array_equal(ids,u['id'])
        level=np.column_stack([v['z'].mean(2),u['z'].mean(1)]).mean(1)
    rows=[]
    for seed in [42,1,2,3,4,5]:
        pos=0
        for k in range(4):
            with np.load(ROOT.parent/f'length/cache/run{seed}/train{k}.npz') as f:
                n,u,e,r,a=[f[j].reshape(-1) for j in ('n','u','event','r','age')]
                sl=slice(pos,pos+len(n))
                np.testing.assert_array_equal(ids[sl],f['id'])
                assert len(np.unique(ids[sl]))==len(n)
            for name,m in [('all',r>=0),('medium',(r==1)&(n>=13)&(n<=24)),('long',(r==1)&(n>=25))]:
                rows.append(dict(seed=seed,schedule=f'train{k}',group=name,
                    **describe(n[m],u[m],e[m],level[sl][m],a[m])))
            pos+=len(n)
        assert pos==len(level)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'signal.csv',index=False)
    print(result.groupby('group')[['C','same_count_C','count_share','age12_share']].mean())


if __name__=='__main__':run()
