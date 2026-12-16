"""Symmetric decomposition of NLL changes in terms of hazard level and timing."""
from retain16 import *


def separate(old,new,u,event):
    delta=new.mean(1,keepdims=True)-old.mean(1,keepdims=True)
    z=np.stack([old,old+delta,new-delta,new],1)
    a,b,c,d=losses(z,u,event).T
    level=.5*((b-a)+(d-c))
    timing=.5*((c-a)+(d-b))
    np.testing.assert_allclose(level+timing,d-a,atol=1e-12,rtol=0)
    return level,timing,d-a


def compare(arms,seeds,file):
    rows=[]
    for i in seeds:
        for k in KEYS[1:]:
            d=block(k)
            def actual(arm):
                z,r=load(arm,i,k,d)
                return z[np.arange(len(r)),r],r
            for ref in ['Balanced','Both']:
                base,r=actual(ref)
                for arm in arms:
                    if arm==ref:continue
                    new,r2=actual(arm)
                    np.testing.assert_array_equal(r,r2)
                    level,timing,total=separate(base,new,d['u'],d['event'])
                    for j in range(3):
                        m=r==j
                        rows.append(dict(seed=i,schedule=k,arm=arm,reference=ref,expert=j,
                                         level=level[m].mean(),timing=timing[m].mean(),total=total[m].mean()))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/(file+'.csv'),index=False)
    print(t[t.reference=='Balanced'].groupby(['arm','expert'])[['level','timing','total']].mean().round(7))


if __name__=='__main__':
    compare(['Both','TimeShared','Level','Time','Joint','Focus'],FIRST,'breakdown')
