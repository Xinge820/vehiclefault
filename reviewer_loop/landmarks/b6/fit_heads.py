"""Matched survival-head refits on four training calendars. All upstream weights fixed."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from data_b6 import HERE, B5, TRAIN, KEYS, SEEDS, a, block, check, save

ARMS = ('TimesNet','Combined','B3')


def logits(S):
    prev = np.c_[np.ones(len(S)),S[:,:-1]]
    z = np.log(prev-S)-np.log(S)
    assert np.isfinite(z).all()
    return z


def predict(z,x,pars):
    shift = ((x-pars['mean']) @ pars['beta']) if pars['beta'].size else np.zeros(len(x))
    out = z*pars['slope']+pars['intercept']+shift[:,None]
    return np.exp(-np.logaddexp(0,out).cumsum(1))


def fit(z,x,u,e,linear):
    # Each row's likelihood is weighted by 1/4, so four copies are one vehicle-equivalent.
    end = a.END
    hit = (np.searchsorted(end,u)[:,None]==np.arange(len(end))) & e[:,None]
    known = (u[:,None]>=end) | hit
    assert hit.sum()==(e & (u<=120)).sum()
    mean = x.mean(axis=0,dtype=np.float64).astype('f')
    center = z.mean(0)
    Z = z-center
    if linear:
        # Scale total feature energy, independent of representation width.
        X = x-mean
        scale = np.sqrt(np.sum(X*X,dtype=np.float64)/len(X))
        assert scale > 0
        X /= scale
    else:
        scale = 1.
        X = np.empty((len(x),0),dtype='f')
    def fun(p):
        b = p[11:].astype('f')
        v = p[:10]+p[10]*Z+(X@b)[:,None]
        residual = (expit(v)*known-hit)/4
        loss = (np.logaddexp(0,v)*known-v*hit).sum()/4
        loss += .5*(p[11:]@p[11:]+(p[10]-1)**2)
        grad = np.r_[residual.sum(0),(residual*Z).sum()+p[10]-1,
                     X.T@residual.sum(1).astype('f')+p[11:]]
        return loss,grad
    start = np.r_[center,1.,np.zeros(X.shape[1])]
    result = minimize(fun,start,jac=True,method='L-BFGS-B',
                      bounds=[(None,None)]*10+[(0.,None)]+[(None,None)]*X.shape[1],
                      options=dict(maxiter=150,ftol=1.e-9))
    if not result.success or result.fun>fun(start)[0]+1e-6:
        raise RuntimeError(result.message)
    p = result.x
    return dict(intercept=p[:10]-p[10]*center,slope=p[10],mean=mean,beta=p[11:]/scale)


def collect(arm,seed,sha):
    key_path = HERE/'cache'/arm/f'run{seed}'
    meta = json.loads((key_path/'verified.json').read_text())
    assert meta['seed']==seed and meta['sha']==sha and max(meta['errors'].values())<1.e-6
    def inputs(key):
        d = block(key)
        with np.load(key_path/(key+'.npz')) as f:
            np.testing.assert_array_equal(d['id'],f['id'])
            return f['S'],f['x'],d
    folds = [inputs(k) for k in TRAIN]
    z = logits(np.vstack([s for s,_,_ in folds]))
    x = np.vstack([v for _,v,_ in folds])
    u,e = [np.concatenate([d[n] for _,_,d in folds]) for n in ('u','event')]
    del folds
    for suffix in ('Cal','Head'):
        label = arm+suffix
        root = HERE/'models'/label/f'run{seed}'
        root.mkdir(parents=True,exist_ok=True)
        path = root/'head.npz'
        if not path.exists():
            params = fit(z,x,u,e,suffix=='Head')
            np.savez(path,sha=sha,**params)
        with np.load(path) as f:
            pars = dict(f)
        assert str(pars['sha']) == sha
        for key in KEYS:
            S,v,d = inputs(key)
            if suffix=='Cal':
                save(arm,seed,key,d,S)
            new = predict(logits(S),v,pars)
            save(label,seed,key,d,new)
            # Equivalent direct affine correction from log-rates plus one projection.
            raw = logits(S)*pars['slope']+pars['intercept']
            if suffix=='Head':
                raw += (v @ pars['beta'] - pars['mean'] @ pars['beta'])[:,None]
            np.testing.assert_allclose(new,expit(-raw).cumprod(1),rtol=2.e-6,atol=2.e-6)
        info = dict(parent=arm,seed=seed,epoch=meta['epoch'],sha=sha,slope=float(pars['slope']),
                    width=len(pars['beta']),training_rows=len(x))
        (root/'verified.json').write_text(json.dumps(info,indent=2))
        print('Verified',label,seed,info['slope'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args = p.parse_args()
    sha = check()
    for arm in args.arms:
        for seed in SEEDS:
            collect(arm,seed,sha)
