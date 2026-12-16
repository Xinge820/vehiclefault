"""Post hoc check on fixed B16 E1 pairs, with original routes inside each trained model."""
from base22 import *
from fixed22 import MODES
from collections import defaultdict


def run():
    data=sc.s.cohorts()
    W=sc.s.grid.paired_weights(data)
    rows=[]
    store=defaultdict(list)
    for i in SEEDS:
        for k in KEYS[1:]:
            d=data[k]
            m=old('Anchor',i,k,d)[1]==1
            ix,groups=sc.masks(d['n'][m],d['age'][m],d['u'][m],d['event'][m])
            w=W[k][:,m].copy()
            def total(a):return ((w@a.T.astype('f'))*w[:,ix]).sum(1,dtype=float)
            den=[total(g) for g in groups[:3]]
            for candidate in ARMS:
                with np.load(ROOT/f'fixed/{candidate}/run{i}/{k}.npz') as q:
                    for key in ['id','age']:np.testing.assert_array_equal(q[key],d[key])
                    pred={a:sc.predictions(q[a].astype(float)[:,None],np.zeros(len(m),int),d)[0][m] for a in MODES}
                for name,g,h in zip(sc.NAMES,groups,den):
                    for a,score in pred.items():
                        credit=sc.s.a.credit(score,ix,g)
                        value=credit.sum()/g.sum()
                        draw=np.divide(total(credit),h,out=np.full(len(h),np.nan),where=h>0)
                        store[candidate,name,a].append(np.r_[value,draw])
                        rows.append(dict(seed=i,schedule=k,candidate=candidate,metric=name,arm=a,C=value))
    pd.DataFrame(rows).to_csv(OUT/'direction.csv',index=False)
    rows=[]
    for candidate,name,a in store:
        if a=='Original':continue
        def get(mode):return np.stack(store[candidate,name,mode]).reshape(6,3,-1).mean(1)
        delta=get(a)-get('Original')
        draws=delta[:,1:].mean(0)
        valid=draws[np.isfinite(draws)]
        lo,hi=np.quantile(valid,[.025,.975])
        rows.append(dict(candidate=candidate,metric=name,arm=a,delta=delta[:,0].mean(),
            draws=len(valid),low=lo,high=hi,wins=(delta[:,0]>0).sum()))
    pd.DataFrame(rows).to_csv(OUT/'direction_paired.csv',index=False)


if __name__=='__main__':run()
