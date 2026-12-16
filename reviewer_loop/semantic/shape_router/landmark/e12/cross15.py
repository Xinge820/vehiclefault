"""Post-hoc diagnostic on vehicles observed under both dispatches across shifts."""
from fit15 import *
from score14 import s


def contrast(df):
    # Repeated visits with the same route get ONE vote per vehicle and route.
    a=df[df.r.isin([1,2])].groupby(['id','r']).gap.mean().unstack().dropna()
    return .5*(a[1]+a[2])


def run_cross():
    data=s.cohorts()
    ids=np.unique(np.concatenate([data[k]['id'] for k in KEYS[1:]]))
    rng=np.random.default_rng(420)
    weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000)
    rows,summary,conf=[],[],[]
    for arm in ['Balanced','Phase','Mix','Same','TimeGroup','Switch','Clock','Roles','ReverseRoles','Both','Shuffle']:
        draws=[]
        for i in SEEDS:
            visits=[]
            for k in KEYS[1:]:
                d=data[k]
                z,r=load_forced(arm,i,k,d)
                if arm=='Phase':
                    teacher=np.load(B13/f'inputs/parts_{k}.npz')['y']
                    table=np.bincount(teacher*3+r,minlength=9).reshape(3,3)
                    for j,row in enumerate(table):
                        conf.append(dict(seed=i,schedule=k,teacher=j,E0=row[0],E1=row[1],E2=row[2]))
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
        gains=[x['swap'] for x in rows if x['arm']==arm]
        summary.append(dict(arm=arm,swap=np.mean(gains),positive=int(np.sum(np.array(gains)>0)),low=lo,high=hi))
    pd.DataFrame(conf).to_csv(OUT/'confusion.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'crossover_seeds.csv',index=False)
    t=pd.DataFrame(summary)
    t.to_csv(OUT/'crossover.csv',index=False)
    print(t.to_string(index=False))


if __name__=='__main__':run_cross()
