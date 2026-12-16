"""Train-only temporal views. The input to inference and the gate remain fixed."""
from common15 import *
from target14 import fold_ids,lgb


def summaries(x,valid):
    n=valid.sum(1)
    row=np.arange(len(n))
    last=x[row,n-1]
    mu=(x*valid[:,:,None]).sum(1)/n[:,None]
    t=np.expm1(x[:,:,0].astype(float))
    span=t[row,n-1]-t[:,0]
    assert (span>0).all()
    gaps=np.diff(t,axis=1)*valid[:,1:]
    avg=span/(n-1)
    sd=np.sqrt(np.maximum(0,(gaps**2).sum(1)/(n-1)-avg**2))
    rel=(t-t[:,0:1])/span[:,None]
    u=(rel-(rel*valid).sum(1)[:,None]/n[:,None])*valid
    slope=np.einsum('nt,ntd->nd',u,x)/(u*u).sum(1)[:,None]
    res=(x-mu[:,None]-u[:,:,None]*slope[:,None])*valid[:,:,None]
    fluct=np.sqrt(np.einsum('ntd,ntd->nd',res,res)/n[:,None])
    movement=(np.abs(np.diff(res,axis=1))*valid[:,1:,None]).sum(1)/(n-1)[:,None]
    early=np.arange(x.shape[1])<n[:,None]//3
    late=(np.arange(x.shape[1])>=n[:,None]-n[:,None]//3)&valid
    trend=np.einsum('nt,ntd->nd',late.astype(float)-early,x)/(n//3)[:,None]
    return [np.column_stack([n,avg,sd,span,mu,last,*v]).astype('f') for v in
            [[],[slope,trend],[fluct,movement]]]


def inputs(k):
    d=block(k,True)
    with np.load(b.BASE/f'{k}.npz') as f:
        for j in ('id','age'):np.testing.assert_array_equal(d[j],f[j])
        x=np.concatenate([d['x'],f['x']],2)
    views=[summaries(x[ix],d['valid'][ix]) for ix in np.array_split(np.arange(len(x)),10)]
    return [np.concatenate(p) for p in zip(*views)]


def boost(X,hit,known,take):
    events=hit[take].sum(0)
    at=known[take]
    base=np.log((events+.5)/(at.sum(0)-events+.5))
    y=hit[take].sum(1)
    def objective(score,ds):
        p=expit(base+score[:,None])
        return (p*at).sum(1)-y,(p*(1-p)*at).sum(1)
    params=dict(objective=objective,learning_rate=.06,num_leaves=7,min_data_in_leaf=650,
                lambda_l2=32.,max_delta_step=1.,feature_fraction=.75,num_threads=6,
                force_col_wise=True,deterministic=True,seed=743,verbosity=-1)
    tree=lgb.train(params,lgb.Dataset(X[take],label=y),num_boost_round=90)
    return base+tree.predict(X[~take],raw_score=True,num_threads=6)[:,None]


def main():
    roster=[block(k) for k in TRAIN]
    ids,u,e=[np.concatenate([d[j] for d in roster]) for j in ('id','u','event')]
    fold=fold_ids(ids)
    hit,known=targets(u,e)
    with np.load(B14/'auxiliary.npz') as ref:
        np.testing.assert_array_equal(ids,ref['id'])
        np.testing.assert_array_equal(fold,ref['fold'])
        old=ref['z']
    X=[np.concatenate(v) for v in zip(*(inputs(k) for k in TRAIN))]
    z=np.empty((len(ids),3,10))
    for j in range(5):
        take=fold!=j
        assert not np.intersect1d(ids[take],ids[~take]).size
        for v,x in enumerate(X):
            z[~take,v]=boost(x,hit,known,take)
            print(j,v,x.shape,flush=True)
    assert np.isfinite(z).all()
    path=HERE/'views.npz'
    if path.exists():
        with np.load(path) as f:np.testing.assert_array_equal(z,f['z'])
    else:np.savez(path,id=ids,fold=fold,z=z)
    r=np.concatenate([np.load(B13/f'inputs/parts_{k}.npz')['y'] for k in TRAIN])
    l=losses(np.concatenate([z,old[:,None]],1),u,e)
    rows=[]
    for j in [-1,0,1,2]:
        for v,name in enumerate(['level','trend','fluctuation','original']):
            mask=r==j if j>=0 else r>=0
            rows.append(dict(group=j,view=name,n=int(mask.sum()),nll=l[mask,v].mean()))
    OUT.mkdir(exist_ok=True)
    t=pd.DataFrame(rows)
    print(t.round(6).to_string(index=False))
    t.to_csv(OUT/'training_views.csv',index=False)


if __name__=='__main__':main()
