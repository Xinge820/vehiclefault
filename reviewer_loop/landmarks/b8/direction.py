"""Probe one regularized Fisher step on the existing ten-bin discrete likelihood."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b7'))
from data7 import block,TRAIN,BASE,a


def design(key,center=None,scale=None):
    d=block(key,True)
    m=d['valid']
    with np.load(BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(f['id'],d['id'])
        x=np.concatenate((d['x'][:,:,:-16],f['x'],d['x'][:,:,-16:]),axis=2)
    x[:,:,2:99]=np.sqrt(x[:,:,2:99])
    if center is None:
        rows=x[m]
        center=rows.mean(0,dtype='d').astype('f')
        scale=rows.std(0,dtype='d').clip(.05).astype('f')
        center[99:-16]=0
        scale[99:-16]=1
    x=np.clip((x-center)/scale,-4,4)
    x[~m]=0
    n=m.sum(1)
    idx=np.maximum(np.arange(32)[None,:]+32-n[:,None],0)//4
    weight=m/np.where(idx==((32-n)//4)[:,None],((n-1)%4+1)[:,None],4)
    mu=np.einsum('ntc,nt->nc',x,weight/weight.sum(1,keepdims=True))
    last=x[np.arange(len(n)),n-1]
    return np.c_[mu,last],d['u'],d['event'],d['id'],center,scale


def pool():
    first=design(TRAIN[0])
    rest=[design(key,*first[-2:]) for key in TRAIN[1:]]
    return tuple(np.concatenate(parts) for parts in list(zip(first,*rest))[:4])


def step(x,u,e):
    hit=(np.searchsorted(a.END,u)[:,None]==np.arange(10))&e[:,None]
    at_risk=(u[:,None]>=a.END)|hit
    p=(hit.sum(0)+.5)/(at_risk.sum(0)+1.)
    g=(hit-at_risk*p).sum(1)
    h=at_risk@(p*(1-p))
    mean=np.average(x,weights=h,axis=0)
    z=x-mean
    sd=np.sqrt(h@np.square(z)/h.sum()).clip(.15)
    z/=sd
    mat=z.T@(z*h[:,None])
    grad=z.T@g
    return mat,grad,sd,mean,h.sum()


def probe():
    x,u,e,ids=pool()
    vehicles,index=np.unique(ids,return_inverse=True)
    is_event=np.bincount(index,weights=e&(u<=120))>0
    folds=StratifiedKFold(4,shuffle=True,random_state=42)
    rows=[]
    sizes=[len(block(key)['id']) for key in TRAIN]
    for k,(tr,te) in enumerate(folds.split(vehicles,is_event)):
        train=np.isin(index,tr)
        mat,g,sd,mean,mass=step(x[train],u[train],e[train])
        for lam in [.03,.15,.75]:
            for stat,sl in [('mean',slice(274)),('last',slice(274,None)),('both',slice(None))]:
                A=mat[sl,sl]
                w=np.linalg.solve(A+np.eye(len(A))*mass*lam,g[sl])/sd[sl]
                score=x[:,sl]@w
                c=[]
                i=0
                for n in sizes:
                    idx=np.arange(i,i+n)[~train[i:i+n]]
                    c.append(a.simple(score[idx],u[idx],e[idx]))
                    i+=n
                rows.append(dict(stat=stat,shrinkage=lam,fold=k,C=np.mean(c)))
    table=pd.DataFrame(rows)
    print(table.groupby(['stat','shrinkage']).C.mean())
    table.to_csv(HERE/'direction.csv',index=False)


if __name__=='__main__':
    probe()
