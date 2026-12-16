"""Matched forced-adapter contrasts within vehicles and subgroup calibration diagnostics."""
from score16 import *
from cross15 import contrast


def run():
    data=s.cohorts()
    ids=np.unique(np.concatenate([data[k]['id'] for k in KEYS[1:]]))
    weights=np.random.default_rng(420).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000)
    rows,summary=[],[]
    for arm in MODELS[1:]:
        draws=[]
        for i in SEEDS:
            visits=[]
            for k in KEYS[1:]:
                d=data[k]
                z,r=load(arm,i,k,d)
                ell=losses(z,d['u'],d['event'])
                gap=np.where(r==1,1.,-1.)*(ell[:,2]-ell[:,1])
                visits.append(pd.DataFrame(dict(id=d['id'],r=r,gap=gap,hit=d['hits'])))
            frame=pd.concat(visits)
            v=contrast(frame)
            take=frame.id.isin(v.index)&frame.r.isin([1,2])
            hit=frame[take].groupby('id').hit.max().sum()
            w=weights[:,np.searchsorted(ids,v.index)]
            draws.append(w@v.values/w.sum(1))
            rows.append(dict(arm=arm,seed=i,vehicles=len(v),observed_events=hit,swap=v.mean()))
        a=np.mean(draws,axis=0)
        lo,hi=np.quantile(a,[.025,.975])
        gains=np.array([x['swap'] for x in rows if x['arm']==arm])
        summary.append(dict(arm=arm,swap=gains.mean(),positive=int((gains>0).sum()),low=lo,high=hi))
    t=pd.DataFrame(rows)
    prev=pd.read_csv(B15/'reports/crossover_seeds.csv')
    for name in ('Balanced','Both'):
        np.testing.assert_allclose(t[t.arm==name].swap,prev[prev.arm==name].swap,atol=1e-12)
    t.to_csv(OUT/'crossover_seeds.csv',index=False)
    table=pd.DataFrame(summary)
    table.to_csv(OUT/'crossover.csv',index=False)
    print(table.round(7).to_string(index=False))


if __name__=='__main__':run()
