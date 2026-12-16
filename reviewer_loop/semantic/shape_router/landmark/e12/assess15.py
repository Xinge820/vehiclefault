"""Compare absolute fit, assigned versus forced experts, and reciprocal exchanges."""
from fit15 import *
from exchange14 import exchange
from score14 import predictions,s
from collections import defaultdict
PILOTS=['Common','Linked','Reverse','Uniform','Direct','Centered','Tilt','Matched','Shared',
        'Within','WithinPool','Level','WithinReverse','TimeGroup','TimeShared','TimeSplit','TimeFlip']


def observations(z,r,d):
    ell=losses(z,d['u'],d['event'])
    chosen=ell[np.arange(len(r)),r]
    p=np.bincount(r,minlength=3)/len(r)
    M=np.stack([ell[r==j].mean(0) for j in range(3)])
    metrics,_=s.values(d,d['bands']['all'],predictions(z,r,d),None)
    return dict(zip(s.COLS,metrics))|dict(nll=chosen.mean(),
                matching=ell.mean(0)@p-chosen.mean(),swap=.5*(M[1,2]+M[2,1]-M[1,1]-M[2,2]),
                **{f'g{j}_e{l}':M[j,l] for j in range(3) for l in range(3)})


def screen():
    data=s.cohorts()
    rows=[]
    for i in FIRST:
        for k in KEYS[1:]:
            d=data[k]
            for arm in ['Balanced','Tied',*PILOTS]:
                rows.append(dict(seed=i,schedule=k,arm=arm,**observations(*load_forced(arm,i,k,d),d)))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'pilot.csv',index=False)
    print(t.groupby('arm').mean(numeric_only=True)[['C_mean120','nll','matching','swap','g1_e1','g2_e2']].round(7).to_string())


def summarize(arms,candidate,controls,prefix=''):
    candidates=[candidate] if isinstance(candidate,str) else candidate
    data=s.cohorts()
    weights=s.grid.paired_weights(data)
    store=defaultdict(list)
    rows=[]
    counts=[]
    for k in KEYS[1:]:
        d=data[k]
        w=weights[k].astype(float)
        teacher=np.load(B13/f'inputs/parts_{k}.npz')['y']
        for i in SEEDS:
            r0=load_forced('Balanced',i,k,d)[1]
            for j in range(3):
                counts.append(dict(seed=i,schedule=k,expert=j,n=(r0==j).sum(),events=d['hits'][r0==j].sum(),
                                   teacher_agrees=(teacher[r0==j]==j).sum()))
            for arm in arms:
                z,r=load_forced(arm,i,k,d)
                np.testing.assert_array_equal(r,r0)
                l=losses(z,d['u'],d['event'])
                actual=l[np.arange(len(r)),r]
                rows.append(dict(arm=arm,seed=i,schedule=k,**observations(z,r,d)))
                _,test=exchange(l,r,w)
                for j in range(3):
                    keep=r==j
                    vals=np.vstack([l[keep].mean(0),(w@(l*keep[:,None]))/(w@keep.astype(float))[:,None]])
                    test[f'E{j}_nll']=vals[:,j]
                    test[f'E{j}_gap']=1.5*(vals[:,j]-vals.mean(1))
                    for h in range(3):
                        if j!=h:test[f'E{j}_vs{h}']=vals[:,j]-vals[:,h]
                change=l[np.arange(len(r)),teacher]-actual
                test['rule_minus_actual']=np.r_[change.mean(),w@change/w.sum(1)]
                for name,v in test.items():store[arm,name].append(v)
    detail=pd.DataFrame(rows)
    detail.to_csv(OUT/(prefix+'dispatch.csv'),index=False)
    pd.DataFrame(counts).to_csv(OUT/(prefix+'counts.csv'),index=False)
    stats=[]
    for (arm,name),v in store.items():
        for cont in (['zero']+controls if arm in candidates else ['zero']):
            if arm==cont:continue
            a=np.stack(v)
            if cont!='zero':a-=np.stack(store[cont,name])
            seeds=a.reshape(3,6,-1).mean(0)
            seeds[np.abs(seeds)<1e-14]=0.
            mean=seeds.mean(0)
            lo,hi=np.quantile(mean[1:],[.025,.975])
            stats.append(dict(arm=arm,control=cont,metric=name,delta=mean[0],low=lo,high=hi,
                              positive=(seeds[:,0]>0).sum(),negative=(seeds[:,0]<0).sum(),
                              first=seeds[:3,0].mean(),later=seeds[3:,0].mean()))
    t=pd.DataFrame(stats)
    t.to_csv(OUT/(prefix+'effects.csv'),index=False)
    print(t[t.arm.isin(candidates)&t.metric.isin(['E1_nll','E2_nll','swap_12','matching'])].round(7).to_string(index=False))


if __name__=='__main__':screen()
