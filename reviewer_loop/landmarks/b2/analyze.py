"""Matched rankings without changing the prediction clock or filtering by outcome."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sksurv.util import Surv
from sksurv.metrics import integrated_brier_score
import hashlib,json
import sys
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT.parents[2]))
from scania_revision.rul import END, HORIZON, restricted_mean, event_mask
SEEDS=[42,1,2]

def areas(S,edges):
    assert np.isfinite(S).all() and (S>=0).all() and (S<=1).all() and (np.diff(S,axis=1)<=0).all()
    assert edges[0]>0 and edges[-1]>=120 and (np.diff(edges)>0).all()
    grid=np.r_[0.,edges]
    curve=np.c_[np.ones(len(S)),S]
    def interp(t):
        k=grid.searchsorted(t)
        pct=(t-grid[k-1])/(grid[k]-grid[k-1])
        return curve[:,k-1]*(1-pct)+curve[:,k]*pct
    mass=-np.diff(curve,axis=1)
    mu=restricted_mean(S,edges,horizon=edges[-1])
    np.testing.assert_allclose(mu,mass@((grid[1:]+grid[:-1])/2)+edges[-1]*S[:,-1])
    mu120=mu if edges[-1]==HORIZON else restricted_mean(S,edges)
    return mu,mu120,np.column_stack([interp(t) for t in END])

def matrices(u,e,h=120,enter=None):
    ix=np.where(e&(u<=h))[0]
    pairs=u[ix,None]<u[None,:]
    if enter is not None:
        pairs&=enter[None,:]<u[ix,None]
    return ix,pairs

def credit(risk,ix,pairs):
    d=risk[ix,None]-risk[None,:]
    return ((d>0)+.5*(d==0))*pairs

def simple(score,u,e,h=120,enter=None):
    ix,pairs=matrices(u,e,h,enter)
    return credit(score,ix,pairs).sum()/pairs.sum()

def load(which):
    if which=='S1':
        d=np.load(ROOT.parents[2]/'scania_landmark_pilot/development.npz')
        age=np.full(len(d['val_id']),100.)
    else:
        d=np.load(ROOT/'data/development.npz')
        age=d['val_age']
    return d,age

def predictions(which,seed,d,age):
    if which=='S1':
        p=ROOT.parents[1]/'solution'/f'run{seed}'/'on'
        val=np.load(p/'V2.npz')
        m=json.loads((p/'verified.json').read_text())
        assert m['epoch']==int(val['epoch']) and m['seed']==seed and m['time_scale']=='horizon'
        grid=END
    else:
        p=ROOT/'fits'/which/f'run{seed}'
        m=json.loads((p/'verified.json').read_text())
        val=np.load(p/'val.npz')
        assert m['epoch']==int(val['epoch']) and m['seed']==seed and m['arm']==which
        assert m['data_sha256']==DATAHASH
        np.testing.assert_array_equal(age,val['age'])
        grid=val['edges']
        np.testing.assert_array_equal(grid,m['edges'])
    np.testing.assert_array_equal(val['id'],d['val_id'])
    return areas(val['S'],grid),grid[-1],int(val['epoch'])

def boot(scores,u,e,h,w):
    ix,pairs=matrices(u,e,h)
    def weighted(m):
        return ((w@m.T.astype('f'))*w[:,ix]).sum(1,dtype='d')
    den=weighted(pairs)
    assert min(den)>0
    mat=np.mean([credit(r,ix,pairs) for r in scores],axis=0)
    return mat.sum()/pairs.sum(),weighted(mat)/den,int(pairs.sum())

def weights(n):
    return np.random.default_rng(420).multinomial(n,np.full(n,1/n),size=1000).astype('f')

def evaluate():
    global DATAHASH
    DATAHASH=hashlib.sha256((ROOT/'data/development.npz').read_bytes()).hexdigest()
    stats=[]; summary=[]; intervals=[]; by_age=[]; clocks=[]; cache={}; paired=[]
    def interval(label,method,c,values,count):
        low,high=np.quantile(values,[.025,.975])
        intervals.append(dict(arm=label,score=method,mean=c,lo=low,hi=high,pairs=count))
    for which in ['S1','H120','full']:
        d,age=load(which)
        ids=d['val_id']; u=d['val_u']; e=d['val_event']
        n=len(u); w=weights(n)
        y=(age+u).round(6)
        tr=Surv.from_arrays(d['train_event'],d['train_u'])
        va=Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
        risk={k:[] for k in ('C120','C_mean120','C_mean_all','C_native_all')}
        for seed in SEEDS:
            (mu,mu120,S),H,epoch=predictions(which,seed,d,age)
            assert H>=u[e].max() or H==120
            row=dict(arm=which,seed=seed,n=n,repairs_H=int((e&(u<=120)).sum()),events=int(e.sum()),H=H,epoch=epoch)
            for k,r in zip(risk,[1-S[:,-1],-mu120,-mu120,-mu]):
                risk[k].append(r)
                row[k]=simple(r,u,e,np.inf if k.endswith('_all') else 120)
            row['IBS12_120']=integrated_brier_score(tr,va,S,END)
            row['absolute_C_descriptive']=simple(-(age+mu),y,e,np.inf)
            row['absolute_overlap_C']=simple(-(age+mu),y,e,np.inf,age)
            row['mean_H120_risk']=(1-S[:,-1]).mean()
            if which!='S1':
                m=json.loads((ROOT/'fits'/which/f'run{seed}/verified.json').read_text())
                assert np.isclose(m['best'],row['C120' if which=='H120' else 'C_native_all'])
                for lo,hi in [(60,110),(110,160),(160,211)]:
                    mask=(age>=lo)&(age<hi)
                    by_age.append(dict(arm=which,seed=seed,lo=lo,hi_exclusive=hi,n=int(mask.sum()),
                        repairs120=int((mask&e&(u<=120)).sum()),events=int((mask&e).sum()),
                        C120=simple(1-S[mask,-1],u[mask],e[mask]),
                        C_mean120=simple(-mu120[mask],u[mask],e[mask]),
                        C_native_all=simple(-mu[mask],u[mask],e[mask],np.inf)))
            stats.append(row)
        cache[which]=(ids,u,e,risk)
        for k,rr in risk.items():
            h=np.inf if k.endswith('_all') else 120
            c,s,count=boot(rr,u,e,h,w)
            interval(which,k,c,s,count)
            paired.append((which,k,c,s))
        if which=='H120':
            ix,ypairs=matrices(y,e,np.inf)
            _,overlap=matrices(y,e,np.inf,age)
            for name,r in [('decision age',-age),('last readout',-(age-d['val_timing'][:,2]).round(6)),
                           ('readout lag',d['val_timing'][:,2]),('readout count',d['val_timing'][:,1])]:
                clocks.append(dict(feature=name,C120=simple(r,u,e),C_all=simple(r,u,e,np.inf),
                    C_total=simple(r,y,e,np.inf),C_total_overlap=simple(r,y,e,np.inf,age),
                    total_pairs=int(ypairs.sum()),non_overlapping=int(ypairs.sum()-overlap.sum())))
    # Difference in ranking of identical validation vehicles with identical labels.
    for left,right,method in [('H120','H120','C_mean120'),('full','full','C_mean120'),
                              ('full','H120','C120'),('full','H120','C_mean120'),('full','H120','C_native_all')]:
        a=next(t for t in paired if t[:2]==(left,method))
        other='C120' if left==right else method
        b=next(t for t in paired if t[:2]==(right,other))
        interval(f'{left}.{method} minus {right}.{other}','paired_delta',a[2]-b[2],a[3]-b[3],None)
    # Two different decisions on common vehicles. Pair sets may differ by decision.
    common=np.intersect1d(cache['S1'][0],cache['H120'][0])
    w=weights(len(common))
    common_table=[]
    for k in ['C120','C_mean120','C_native_all']:
        for arm,(ids,u,e,risk) in cache.items():
            ix=pd.Index(ids).get_indexer(common)
            assert min(ix)>=0
            c,s,count=boot([r[ix] for r in risk[k]],u[ix],e[ix],np.inf if k.endswith('_all') else 120,w)
            if arm=='S1': base_c,base_s=c,s
            lo,hi=np.quantile(s-base_s,[.025,.975])
            common_table.append(dict(method=k,arm=arm,n=len(common),pairs=count,C=c,delta_S1=c-base_c,lo=lo,hi=hi))
    df=pd.DataFrame(stats)
    cols=['C120','C_mean120','C_mean_all','C_native_all','IBS12_120','absolute_C_descriptive','absolute_overlap_C','mean_H120_risk']
    for k,g in df.groupby('arm',sort=False):
        summary.append(dict(arm=k,**{c+'_'+fn:float(getattr(g[c],fn)()) for c in cols for fn in ('mean','std')}))
    for name,rows in [('scores',stats),('summary',summary),('intervals',intervals),('bands',by_age),('common',common_table),('clocks',clocks)]:
        pd.DataFrame(rows).to_csv(ROOT/(name+'.csv'),index=False)
    print(df.round(5).to_string(index=False))
    print(pd.DataFrame(intervals).round(5).to_string(index=False))
    print(pd.DataFrame(common_table).round(5).to_string(index=False))
if __name__=='__main__': evaluate()
