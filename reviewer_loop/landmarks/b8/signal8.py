"""Probe local statistics by vehicle-grouped folds restricted to training vehicles."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b7'))
from data7 import TRAIN,block,BASE,a


def pool(z,valid):
    n=valid.sum(1)
    w=valid/n[:,None]
    ix=np.arange(len(z))
    last=z[ix,n-1]
    return np.einsum('ntd,nt->nd',z,w),last


def summaries(key):
    d=block(key,True)
    with np.load(BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(f['id'],d['id'])
        x=np.concatenate((d['x'][:,:,:-16],f['x'],d['x'][:,:,-16:]),axis=2)
    m=d['valid']
    x[:,:,2:99]=np.sqrt(x[:,:,2:99])
    avg,last=pool(x,m)
    y=np.log1p(1e5*x[:,:,2:99]**2)
    hist,tail=pool(y,m)
    log=np.c_[avg[:,:2],hist,avg[:,99:]]
    rec=np.c_[last[:,:2],tail,last[:,99:]]
    return {k:d[k] for k in ['u','event','id']}, (avg,last,log,rec)


def fit(x,u,e,lam):
    y=u.clip(max=120)
    order=np.argsort(-y)
    hit=(e & (u<=120))[order]
    ends=np.searchsorted(-y[order],-y[order][hit],side='right')-1
    M=x[order]
    def fun(w):
        v=M@w
        r=np.exp(v-v.max())
        den=np.cumsum(r)[ends]
        grad=np.bincount(ends,weights=1/den,minlength=len(v))[::-1].cumsum()[::-1]
        return (np.log(den)+v.max()-v[hit]).sum()+.5*lam*(w@w), M.T@(r*grad-hit)+lam*w
    opt=minimize(fun,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B')
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def run():
    data,stats=zip(*(summaries(k) for k in TRAIN))
    ids,u,e=[np.concatenate([d[k] for d in data]) for k in ['id','u','event']]
    avg,last,log,rec=map(np.vstack,zip(*stats))
    groups=dict(mean=avg,last=last,log_mean=log,log_last=rec,avg_last=np.c_[avg,last],
                log_both=np.c_[log,rec],config_time=avg[:,99:188],
                counters=avg[:,186:],hist=log[:,2:99])
    compare(groups,u,e,ids,[len(d['id']) for d in data],HERE/'signal.csv')


def compare(groups,u,e,ids,sizes,path):
    vehicles,index=np.unique(ids,return_inverse=True)
    hit=np.bincount(index,weights=e&(u<=120))>0
    folds=StratifiedKFold(4,shuffle=True,random_state=42)
    rows=[]
    for k,(tr,te) in enumerate(folds.split(vehicles,hit)):
        train=np.isin(index,tr)
        test=np.isin(index,te)
        assert np.all(train!=test)
        for name,x in groups.items():
            z=((x-x[train].mean(0))/x[train].std(0).clip(.05)).clip(-4,4)
            w=fit(z[train],u[train],e[train],500)
            scores=z@w
            c=[]
            start=0
            for size in sizes:
                stop=start+size
                idx=np.arange(start,stop)[test[start:stop]]
                c.append(a.simple(scores[idx],u[idx],e[idx]))
                start=stop
            rows.append(dict(fold=k,stat=name,C=np.mean(c)))
            print(rows[-1],flush=True)
    table=pd.DataFrame(rows)
    print(table.groupby('stat').C.mean().sort_values())
    table.to_csv(path,index=False)


if __name__=='__main__':
    run()
