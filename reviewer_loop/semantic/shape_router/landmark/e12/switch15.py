"""Post hoc. Train E1 minus E2 on repeated histories, never across vehicles."""
from fit15 import *
from temporal15 import profiles


def paired(ids,r,x,res):
    a,b=[],[]
    _,ix=np.unique(ids,return_inverse=True)
    for j in (1,2):
        sel=r==j
        n=np.bincount(ix[sel],minlength=ix.max()+1)
        group=np.zeros((len(n),x.shape[1]+res.shape[1]))
        np.add.at(group,ix[sel],np.column_stack([x[sel],res[sel]]))
        a.append(group/np.maximum(1,n[:,None]))
        b.append(n>0)
    both=b[0]&b[1]
    u,v=[g[both] for g in a]
    p=x.shape[1]
    return .5*(u[:,:p]+v[:,:p]),.5*(u[:,p:]-v[:,p:])


def estimate_pair(tr):
    A=profiles(tr)['TimeShared']
    x=tr['x']
    y,fold=aux(tr)
    z=x@(tr['w']+A[0])+tr['bias']
    with np.load(HERE/'horizons.npz') as f:
        np.testing.assert_array_equal(fold,f['fold'])
        np.testing.assert_array_equal(tr['ids'],f['id'])
        timing=f['z']-z
    residual=np.column_stack([y.mean(1)-z.mean(1),timing-timing.mean(1,keepdims=True)])
    X,Y=paired(tr['ids'],tr['r'],x,residual)
    print(tr['seed'],len(X),'training switchers',flush=True)
    coef=.5*ridge(X,Y,512)
    sign=np.array([0,1,-1])[:,None,None]
    return dict(Switch=A+sign*coef[:,:1],Clock=A+sign*coef[:,1:])


if __name__=='__main__':run(SEEDS,estimate_pair)
