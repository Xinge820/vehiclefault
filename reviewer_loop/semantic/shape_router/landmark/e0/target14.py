"""Training-only, vehicle-folded auxiliary hazard scores for testing shrinkage."""
from fit14 import HERE,TRAIN,targets,b,block,np,pd,digest
from scipy.special import expit
from sklearn.model_selection import KFold
import lightgbm as lgb


def extract(key):
    d=block(key,True)
    with np.load(b.BASE/(key+'.npz')) as extra:
        for j in ('id','age'):
            np.testing.assert_array_equal(extra[j],d[j])
        x=np.concatenate([d['x'],extra['x']],2)
    n=d['valid'].sum(1)
    last=x[np.arange(len(n)),n-1]
    mu=x.sum(1)/n[:,None]
    sd=np.sqrt(np.maximum(0,(x*x).sum(1)/n[:,None]-mu**2))
    t=np.expm1(x[:,:,0].astype(float))
    gap=(np.diff(t,axis=1)*d['valid'][:,1:])
    avg=gap.sum(1)/(n-1)
    var=np.sqrt(np.maximum(0,(gap**2).sum(1)/(n-1)-avg**2))
    X=np.column_stack([mu,sd,last,last-x[:,0],n,avg,var,d['age']]).astype('f')
    return X,d['id'],d['u'],d['event']


def fold_ids(ids):
    vehicles,idx=np.unique(ids,return_inverse=True)
    fold=np.full(len(vehicles),-1)
    for j,(_,test) in enumerate(KFold(5,shuffle=True,random_state=743).split(vehicles)):
        fold[test]=j
    assert fold.min()==0
    return fold[idx]


def main():
    X,ids,u,e=map(np.concatenate,zip(*(extract(k) for k in TRAIN)))
    fold=fold_ids(ids)
    hit,known=targets(u,e)
    pred=np.zeros((len(u),10))
    report=[]
    for j in range(5):
        take=fold!=j
        assert not np.intersect1d(ids[take],ids[~take]).size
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
        pred[~take]=base+tree.predict(X[~take],raw_score=True,num_threads=6)[:,None]
        report.append(dict(fold=j,vehicles=len(np.unique(ids[~take])),rows=(~take).sum(),
                           events=hit[~take].sum(),mean=pred[~take].mean()))
        print(report[-1],flush=True)
    out=HERE/'auxiliary.npz'
    vals=dict(z=pred,id=ids,fold=fold)
    if out.exists():
        with np.load(out) as old:
            for k,v in vals.items():np.testing.assert_array_equal(v,old[k])
    else:np.savez(out,**vals)
    pd.DataFrame(report).to_csv(HERE/'folds.csv',index=False)


if __name__=='__main__':main()
