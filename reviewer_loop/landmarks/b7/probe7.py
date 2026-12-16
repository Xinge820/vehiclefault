"""Out-of-fold linear Cox diagnostics. Only train0. No additional model selection on val."""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import pandas as pd
from data7 import HERE,BASE,block,a


def cox(x,u,e):
    idx = np.argsort(-np.minimum(u,120))
    t = -np.minimum(u[idx],120)
    ends = np.searchsorted(t,t[e[idx]],side='right')-1
    M = x[idx]
    def objective(w):
        v = M@w
        r = np.exp(v)
        den = np.cumsum(r)[ends]
        loss = (np.log(den) - v[e[idx]]).sum()+50*w@w
        cum = np.bincount(ends,weights=1/den,minlength=len(v))[::-1].cumsum()[::-1]
        grad = M.T@(r*cum-e[idx])+100*w
        return loss,grad
    res = minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert res.success
    return res.x


def run():
    d = block('train0',True)
    with np.load(BASE/'train0.npz') as g:
        np.testing.assert_array_equal(d['id'],g['id'])
        ex = g['x']
    n = d['valid'].sum(1)
    def summary(x):
        last = x[np.arange(len(n)),n-1]
        mu = x.sum(1,dtype='d')/n[:,None]
        return np.c_[last,mu]
    base = np.c_[np.log(n),summary(d['x'])]
    time = ex[:,0,:2]
    levels = summary(ex[:,:,2:])
    hit = d['event'] & (d['u']<=120)
    folds = StratifiedKFold(5,shuffle=True,random_state=42)
    rows = []
    for v,x in [('original',base),('clock',np.c_[base,time]),('levels',np.c_[base,time,levels])]:
        for k,(tr,te) in enumerate(folds.split(x,hit)):
            scaler = StandardScaler().fit(x[tr])
            X = scaler.transform(x).clip(-4,4)
            coef = cox(X[tr],d['u'][tr],hit[tr])
            rows.append(dict(input=v,fold=k,C=a.simple(X[te]@coef,d['u'][te],d['event'][te])))
    tab = pd.DataFrame(rows)
    print(tab.pivot(index='fold',columns='input',values='C'))
    print(tab.groupby('input').C.mean())
    tab.to_csv(HERE/'probe.csv',index=False)

if __name__=='__main__':
    run()
