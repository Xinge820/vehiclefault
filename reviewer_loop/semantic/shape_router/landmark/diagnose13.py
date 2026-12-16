"""Separate route agreement from subsequent trajectory geometry. Development only."""
from collections import defaultdict
from scipy.stats import norm
import numpy as np
import pandas as pd
from data13 import HERE,LAND,KEYS,CACHE

SEEDS=(42,1,2,3,4,5)
MODES=('early','grid')


def load_inputs():
    out={}
    for k in KEYS[1:]:
        with np.load(HERE/'followup'/(k+'.npz')) as f:
            out[k]=dict(f)
        with np.load(CACHE/f'parts_{k}.npz') as f:
            for j in ['id','age']:
                np.testing.assert_array_equal(f[j],out[k][j])
            out[k].update(teacher=f['y'],usable=f['x'][:,-1]==0)
    return out


def get(arm,i,k,d):
    if arm=='Rule':
        return d['teacher']
    root=LAND/'b10' if arm=='Coord' else HERE
    with np.load(root/'predictions'/arm/f'run{i}'/(k+'.npz')) as p:
        for j in ['id','age']:
            np.testing.assert_array_equal(p[j],d[j])
        if arm!='Coord':
            np.testing.assert_array_equal(p['teacher'],d['teacher'])
        return p['router'].reshape(-1)


def effect(route,y,h):
    # E1 minus E2, with E0 excluded. Each endpoint uses the same eligible vehicles.
    after=np.c_[np.log(.01+y[:,1]),np.log(.01+y[:,3]),np.log1p(y[:,5]),y[:,6]]
    ok=np.isfinite(y[:,:4]).all(1)&np.isfinite(after).all(1)
    use=ok&(route!=0)
    z=np.c_[h,after][use]
    z=(z-z.mean(0))/z.std(0).clip(.01)
    design=np.c_[route[use]==1,np.ones(use.sum()),z,z*z]
    a=np.linalg.pinv(design)
    np.testing.assert_allclose((a@design)[0],np.eye(len(a))[0],atol=1e-7)
    v=y[use][:,[0,2]]
    beta=a@v
    psi=np.zeros((len(y),2))
    psi[use]=a[0,:,None]*(v-design@beta)
    return beta[0],psi,ok


def summarize(cohort,arms,seeds,data):
    all_ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    aggregates=defaultdict(list)
    observations,classes,cells,metrics=[],[],[],[]
    for arm in arms:
        for seed in (seeds if arm!='Rule' else [0]):
            for k,d in data.items():
                route=get(arm,seed,k,d)
                ix=np.searchsorted(all_ids,d['id'])
                row=dict(arm=arm,seed=seed,schedule=k)
                y=d['teacher']
                mat=np.bincount(y*3+route,minlength=9).reshape(3,3)
                usable=d['usable']
                for j,counts in enumerate(mat):
                    cells.append(dict(**row,teacher=j,E0=counts[0],E1=counts[1],E2=counts[2]))
                metrics.append(dict(**row,n=len(route),accuracy=(y==route).mean(),
                                    valid_accuracy=(y[usable]==route[usable]).mean(),
                                    macro_recall=(mat.diagonal()/mat.sum(1)).mean(),
                                    fallback=int((~usable).sum()),fallback_E0=int((route[~usable]==0).sum())))
                for window in MODES:
                    values=d[window]
                    coefs,psi,ok=effect(route,values,d['controls'])
                    for j in range(3):
                        g=route==j
                        mask=g&ok
                        classes.append(dict(**row,window=window,expert=j,n=g.sum(),used=mask.sum(),
                                            hist=values[mask,0].mean(),rate=values[mask,2].mean()))
                    for j,name in enumerate(('hist','rate')):
                        observations.append(dict(**row,window=window,outcome=name,
                                                 n=int((ok&(route!=0)).sum()),delta=coefs[j]))
                        vec=np.zeros(len(all_ids)+1)
                        vec[0]=coefs[j]
                        vec[1+ix]=psi[:,j]
                        aggregates[arm,window,name].append(vec)
    avg={key:np.mean(v,axis=0) for key,v in aggregates.items()}
    estimates=[]
    for (arm,window,name),v in avg.items():
        refs=['zero']
        if arm=='Parts':
            refs.extend([r for r in ('Coord','Rule','Other') if r in arms])
        for ref in refs:
            x=v if ref=='zero' else v-avg[ref,window,name]
            se=np.linalg.norm(x[1:])
            u=norm.ppf(1-.05/8)*se
            estimates.append(dict(cohort=cohort,arm=arm,control=ref,window=window,outcome=name,
                                  delta=x[0],low=x[0]-1.96*se,high=x[0]+1.96*se,
                                  sim_low=x[0]-u,sim_high=x[0]+u))
    return {k:pd.DataFrame(v) for k,v in dict(shape=estimates,groups=classes,confusion=cells,
                                              agreement=metrics,by_seed=observations).items()}


def run(primary=False):
    data=load_inputs()
    folder=HERE/('primary' if primary else 'reports')
    folder.mkdir(exist_ok=True)
    tables=summarize('all',['Parts','Coord','Rule'],SEEDS,data)
    if not primary:
        extra=summarize('original',['Parts','Other','Rule'],SEEDS[:3],data)
        for name,df in tables.items():
            t=extra[name]
            tables[name]=pd.concat([df,t if name=='shape' else t[t.arm=='Other']],ignore_index=True)
    for name,df in tables.items():
        df.to_csv(folder/(name+'.csv'),index=False)
    print(tables['shape'].query("arm=='Parts' and window=='grid'").round(5).to_string(index=False))


if __name__=='__main__':
    import sys
    run('--primary' in sys.argv)
