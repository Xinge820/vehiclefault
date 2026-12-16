"""Condition on the repair time, schedule and medium history band."""
import fit19 as engine
from fit19 import *
from score19 import score
from reverse18 import risk_derivative
EXTRA=['Case','FullCase','Delayed','Safe']
DEST=OUT/'matched'


def risk_sets(d,late):
    u,n=d['u'],d['n']
    lower=np.digitize(n,[13,19,25])
    cases=np.flatnonzero(d['event']&(u<=120)&(u>(36 if late else 0))&(n>=13)&(n<=24))
    for j in cases:
        ok=(lower==lower[j])&(d['schedule']==d['schedule'][j])&(u>u[j])
        if ok.any():
            others=np.flatnonzero(ok)
            assert d['id'][j] not in d['id'][others]
            yield j,others


def objective(d,z,X,late):
    # Hessian is a sum of softmax-weighted risk-set covariances.
    weights=np.zeros(len(X))
    center=[]
    g=np.zeros(X.shape[1])
    for j,other in risk_sets(d,late):
        rows=np.r_[j,other]
        col=np.searchsorted(np.arange(12,121,12),d['u'][j])
        logits=z[rows,col]
        p=np.exp(logits-logits.max())
        p/=p.sum()
        mu=p@X[rows]
        weights[rows]+=p
        g+=X[j]-mu
        center.append(mu)
    Z=np.array(center)
    H=X.T@(X*weights[:,None])-Z.T@Z
    return g,H,len(Z)


def extra_space(x,d,z):
    r,J=risk_derivative(z)
    n=d['n']
    L=n>=25
    obs=L&d['event']&(d['u']<=120)
    rows=[J*L,J*obs*(r+d['u'])]
    for m in [(n>=13)&(n<=24),L]:
        rows.append(J*m*(r-r[m].mean()))
    return null_space(np.stack(rows)@x)


def matched(d,z,h,M):
    L=d['n']>=25
    Q=null_space(M)
    for arm in EXTRA:
        basis=np.eye(h.shape[1]) if arm=='FullCase' else Q
        P=basis@project(h@basis,d['n'])
        if arm=='Safe':P=P@extra_space(h@P,d,z)
        X=h@P
        g,H,count=objective(d,z,X,arm=='Delayed')
        R=X[L].T@X[L]/L.sum()
        lam=np.trace(H)/16
        v=.5*P@solve(H+count*R+lam*np.eye(len(H)),g,assume_a='pos')
        yield arm,v


def load_extra(arm,i,k,d):
    with patch.object(engine,'ARMS',EXTRA):
        return load(arm,i,k,d)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with patch.multiple(engine,ARMS=EXTRA,MAIN=None,OUT=DEST,proposals=matched):run()
    score(EXTRA,EXTRA[0],DEST,load_extra)
