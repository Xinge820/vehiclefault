"""Retain directions more active among medium histories than long histories."""
import fit19 as engine
from fit19 import *
from score19 import score
from scipy.linalg import eigh
ARMS3=['Contrast','Complement','Wide','Unfiltered']
DEST=OUT/'contrast'


def selective(X,m,L):
    U=X[m]
    Y=X[L]
    C=U.T@U/len(U)
    R=Y.T@Y/len(Y)
    vals,Q=eigh(C,R+.25*np.trace(R)/len(R)*np.eye(len(R)))
    if not (vals>1).any():raise ValueError('No length-specific directions')
    return np.linalg.qr(Q[:,vals>1])[0]


def focus(d,z,h,M):
    n=d['n']
    L=n>=25
    for name in ARMS3:
        m=(n>=13)&(n<=(24 if name in ['Wide','Unfiltered'] else 18))
        Q=null_space(M) if name=='Complement' else np.eye(h.shape[1])
        P=Q@project(h@Q,n)
        if name!='Unfiltered':P=P@selective(h@P,m,L)
        X=h@P
        g,w=terms(d['u'][m],d['event'][m],z[m])
        H=X[m].T@(X[m]*w[:,None])
        R=X[L].T@X[L]/L.sum()
        reg=w.sum()*R+np.trace(H)/16*np.eye(len(H))
        v=.5*P@solve(H+reg,X[m].T@g,assume_a='pos')
        print(name,P.shape[1],np.std(h[m]@v),np.std(h[L]@v),flush=True)
        yield name,v


def load_focus(arm,i,k,d):
    with patch.object(engine,'ARMS',ARMS3):
        return load(arm,i,k,d)


if __name__=='__main__':
    from audit19 import assess
    DEST.mkdir(exist_ok=True)
    with patch.multiple(engine,ARMS=ARMS3,MAIN=None,OUT=DEST,proposals=focus):run()
    score(ARMS3,ARMS3[0],DEST,load_focus)
    assess(ARMS3,load_focus,DEST)
