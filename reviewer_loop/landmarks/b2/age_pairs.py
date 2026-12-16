"""Exploratory breakdown after the main results. All vehicles retained."""
import analyze as a
import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv

def band(age):
    return np.searchsorted([110.,160.],age,side='right')

def run():
    d,age=a.load('H120')
    a.DATAHASH=a.hashlib.sha256((a.ROOT/'data/development.npz').read_bytes()).hexdigest()
    y=d['val_u']; e=d['val_event']
    group=band(age); tr=band(d['train_age'])
    ix,pairs=a.matrices(y,e)
    within=group[ix,None]==group[None,:]
    w=a.weights(len(y))
    sets={'all':pairs,'within_band':pairs&within,'across_bands':pairs&~within}
    stats=[]
    survival=np.zeros((len(age),10))
    at_event=np.zeros(len(age))
    for j,label in enumerate(['60_to_lt110','110_to_lt160','160_to_210']):
        use=tr==j
        valid=group==j
        sets[label]=pairs&within&valid[None,:]
        G=CensoringDistributionEstimator().fit(Surv.from_arrays(d['train_event'][use],d['train_u'][use]))
        survival[valid]=G.predict_proba(a.END)
        at_event[valid]=G.predict_proba(np.minimum(y[valid],120))
        stats.append(dict(age_band=label,eligible=int(valid.sum()),train_n=int(use.sum()),
                          repairs=int(e[valid].sum()),repairs120=int((e[valid]&(y[valid]<=120)).sum()),
                          censored_early=int((~e[valid]&(y[valid]<120)).sum()),G120=survival[valid][0,-1]))
    assert (at_event>0).all() and (survival>0).all()
    print(pd.DataFrame(stats).to_string(index=False))
    pd.DataFrame(stats).to_csv(a.ROOT/'age_support.csv',index=False)
    def weighted(mat):
        return (w@mat.T.astype('f')*w[:,ix]).sum(1,dtype='d')
    denom={k:weighted(v) for k,v in sets.items()}
    rows=[]; ibs=[]
    for arm in ['H120','full']:
        credits=[]
        for seed in a.SEEDS:
            (_,m,S),_,_=a.predictions(arm,seed,d,age)
            credits.append(a.credit(-m,ix,pairs))
            err=(e[:,None]&(y[:,None]<=a.END))*S**2/at_event[:,None]+(y[:,None]>a.END)*(1-S)**2/survival
            ibs.append(dict(arm=arm,seed=seed,IBS_stratified=a.trapezoid(err.mean(0),a.END)/108))
        value=np.mean(credits,axis=0)
        for k,v in sets.items():
            assert (denom[k]>0).all()
            low,high=np.quantile(weighted(value*v)/denom[k],[.025,.975])
            rows.append(dict(arm=arm,subset=k,pairs=int(v.sum()),C=(value*v).sum()/v.sum(),low=low,high=high))
    result=pd.DataFrame(rows)
    print(result.to_string(index=False))
    print(pd.DataFrame(ibs).groupby('arm').IBS_stratified.mean())
    result.to_csv(a.ROOT/'age_pairs.csv',index=False)
    pd.DataFrame(ibs).to_csv(a.ROOT/'age_ibs.csv',index=False)

if __name__=='__main__':run()
