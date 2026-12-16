"""Compare continuous OOF residuals with sparse event supervision."""
import fit18 as a
import score18 as sc
from fit18 import *
from fit15 import aux
MORE=['Fold','Both','Joint']
DEST=OUT/'fold'


def soft(d,seed):
    ids,keep=[],[]
    for k in TRAIN:
        with np.load(STORE/f'run{seed}/{k}.npz') as cache:
            ids.append(cache['id'])
            keep.append(cache['r']==1)
    ids,keep=np.concatenate(ids),np.concatenate(keep)
    np.testing.assert_array_equal(ids[keep],d['id'])
    V,fold=aux(dict(ids=ids))
    assert pd.DataFrame(dict(id=ids,fold=fold)).groupby('id').fold.nunique().max()==1
    return V[keep].mean(1)


def estimate4(d,score,seed):
    rows=[]
    target=soft(d,seed)
    def revised(x,n,z,u,event):
        P=project(x,n)
        X=x@P
        m=(n>=13)&(n<=18)
        long=n>=25
        hit,known=fit.targets(u,event)
        p=expit(z)
        out={}
        for name in MORE:
            w=m/m.sum()
            if name!='Fold':w+=long/long.sum()
            if name=='Joint':
                g=(hit-known*p).sum(1)
                info=(known*p*(1-p)).sum(1)
            else:
                g=target-z.mean(1)
                info=np.ones(len(x))
            H=X.T@(X*(w*info)[:,None])
            v=.5*P@solve(H+np.trace(H)/16*np.eye(len(H)),X.T@(w*g),assume_a='pos')
            y=x@v
            out[name]=v
            rows.append(dict(arm=name,seed=seed,mid=y[m].mean(),long=y[long].mean(),sd=y.std()))
        return out
    with patch.object(a,'update',new=revised):
        result,_=estimate(d,score,seed)
    return result,rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with patch.multiple(f,ROOT=ROOT,ARMS=MORE,estimate=estimate4):
        rows=[]
        for i in SEEDS:
            rows.extend(f.train(i))
            pd.DataFrame(rows).to_csv(DEST/'train.csv',index=False)
    with patch.multiple(a,ARMS=MORE),patch.multiple(sc,OUT=DEST,MAIN=MORE[0],ARMS=MORE,MODELS=sc.REF+MORE):
        sc.summarize()
