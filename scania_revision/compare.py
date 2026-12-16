"""Validation-only comparisons. Bootstrap samples vehicles, holding predictions fixed."""
from train import HERE,PILOT
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.metrics import brier_score,cumulative_dynamic_auc
from sksurv.util import Surv
from sklearn.metrics import normalized_mutual_info_score, f1_score
from scipy.integrate import trapezoid

def metrics(run,partial=False):
    d=np.load(PILOT/'development.npz')
    u,e=d['val_u'],d['val_event']
    n=len(u)
    valid=e&(u<=120)
    pairs=u[valid,None]<u[None,:]
    lengths=d['val_timing'][:,0].astype(int)
    same=pairs&(lengths[valid,None]==lengths[None,:])
    tr=Surv.from_arrays(d['train_event'],d['train_u'])
    va=Surv.from_arrays(e&(u<=120),np.minimum(u,121))
    grid=np.arange(12.,121.,12.)
    rng=np.random.default_rng(420)
    w=rng.multinomial(n,np.full(n,1/n),size=1000).astype('float32')
    def weighted(mat):
        return ((w@mat.T.astype('float32'))*w[:,valid]).sum(axis=1,dtype=float)
    denom=weighted(pairs)
    assert (denom>0).all()
    def km120(mask):
        if not mask.any(): return np.nan
        t,s=kaplan_meier_estimator(e[mask],u[mask])
        if t[-1]<120: return np.nan
        return 1-np.r_[1.,s][np.searchsorted(t,120.,side='right')]
    print('val',n,'events',valid.sum(),'pairs',pairs.sum(),'matched pairs',same.sum(),'KM120',km120(u>0))
    rows,route,groups=[],[],[]
    boot={}
    models=['KM','TimeCox','CoxPH','RSF','Pilot','LSTM','TimesNet','V1','V2']
    if not (run/'V1.npz').exists() and run.name in ('run1','run2'):
        models.remove('V1')
    for name in models:
        if name in ('KM','TimeCox','CoxPH','RSF','Pilot'):
            path=PILOT/(('Proposed' if name=='Pilot' else name)+'.npz')
        else: path=run/(name+'.npz')
        if partial and not path.exists(): continue
        a=np.load(path)
        assert np.array_equal(a['id'],d['val_id'])
        S=a['S']
        assert S.shape==(n,10) and np.isfinite(S).all() and ((0<=S)&(S<=1)).all() and (np.diff(S,axis=1)<=1.e-8).all()
        r=1-S[:,-1]
        dif=r[valid,None]-r[None,:]
        match=(dif>0)+.5*(dif==0)
        c=match[pairs].mean()
        boot[name]=weighted(match*pairs)/denom
        lo,hi=np.quantile(boot[name],[.025,.975])
        auc,_=cumulative_dynamic_auc(tr,va,1-S[:,[3,9]],grid[[3,9]])
        _,bs=brier_score(tr,va,S,grid)
        rows.append(dict(model=name,epoch=int(a['epoch']) if 'epoch' in a else None,C120=c,low=lo,high=hi,
            C_same_length=match[same].mean(),AUC48=auc[0],AUC120=auc[1],
            IBS=trapezoid(bs,grid)/108,Brier120=bs[-1],mean_risk=r.mean()))
        if 'router' in a:
            pred,y=a['router'],a['teacher']
            pad=lengths<32
            route.append(dict(model=name,nmi_length=normalized_mutual_info_score(lengths,pred),
                nmi_pad=normalized_mutual_info_score(pad,pred),match_teacher=(pred==y).mean(),
                teacher_F1=f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)))
            for k in range(3):
                mask=pred==k
                groups.append(dict(model=name,expert=k,selected=mask.sum(),padded=(mask&pad).sum(),
                    full=(mask&~pad).sum(),teacher=(y==k).sum(),events120=(mask&valid).sum(),
                    km120=km120(mask),n_after120=(mask&(u>120)).sum()))
    tab=pd.DataFrame(rows)
    print(tab.round(6).to_string(index=False))
    comps=[]
    point=tab.set_index('model').C120
    for target in ['V1','V2']:
        if target not in boot: continue
        for other in boot:
            if target==other: continue
            low,high=np.quantile(boot[target]-boot[other],[.025,.975])
            comps.append(dict(model=target,reference=other,delta_C=point[target]-point[other],low=low,high=high))
    for fname,frame in [('metrics',tab),('paired',pd.DataFrame(comps)),('routing',pd.DataFrame(route)),('groups',pd.DataFrame(groups))]:
        if fname!='metrics': print(frame.round(6).to_string(index=False))
        if not partial: frame.to_csv(run/(fname+'.csv'),index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'run42')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    metrics(args.out,args.partial)

