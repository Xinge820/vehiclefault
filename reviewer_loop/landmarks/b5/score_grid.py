"""Schedule-specific estimates and paired changes across linked development vehicles."""
from pathlib import Path
import sys, argparse
import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b2'))
import analyze as a

KEYS=('plan','shift1','shift2','shift3')
METRICS=('C_mean120','C120','IBS','event_RMSE')
SEEDS=(42,1,2)

def get(key):
    path=HERE.parent/'b2/data/development.npz' if key=='plan' else HERE.parent/'b4'/f'{key}.npz'
    with np.load(path) as f:
        d={name:f['val_'+name] for name in ('id','age','event','u')}
    assert len(set(d['id']))==len(d['id'])
    return d

def paired_weights(data):
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    base=a.weights(len(ids))
    return {key:base[:,np.searchsorted(ids,d['id'])].copy() for key,d in data.items()}

def evaluate(arms,seeds,dest,plan_only=False,paired_draws=None):
    with np.load(HERE.parent/'b2/data/development.npz') as f:
        train=a.Surv.from_arrays(f['train_event'],f['train_u'])
    censor=CensoringDistributionEstimator().fit(train)
    data={k:get(k) for k in KEYS}
    weights=paired_weights(data)
    rows=[]; stats={}; group=[]
    for key,d in data.items():
        if plan_only and key!='plan':continue
        u,e=d['u'],d['event']
        hits=a.event_mask(u,e)
        valid=a.Surv.from_arrays(hits,np.minimum(u,121.))
        wc=(e[:,None]&(u[:,None]<=a.END))/censor.predict_proba(np.minimum(u,120))[:,None]
        ws=(u[:,None]>a.END)/censor.predict_proba(a.END)
        w=weights[key]
        wh=w[:,hits]
        for arm in arms:
            values=[[] for _ in METRICS]
            for seed in seeds:
                src=HERE/'predictions'/arm/f'run{seed}'/f'{key}.npz'
                if plan_only:
                    from rotate_center import folder
                    src=folder(arm,seed)/'val.npz'
                with np.load(src) as p:
                    np.testing.assert_array_equal(p['id'],d['id'])
                    np.testing.assert_array_equal(p['age'],d['age'])
                    _,mu,S=a.areas(p['S'],a.END)
                risk=1-S[:,-1]
                ibs=a.trapezoid(wc*S**2+ws*(1-S)**2,a.END,axis=1)/108
                np.testing.assert_allclose(ibs.mean(),a.integrated_brier_score(train,valid,S,a.END))
                err=(mu[hits]-u[hits])**2
                for store,arr in zip(values,(-mu,risk,ibs,err)):store.append(arr)
                rows.append(dict(arm=arm,seed=seed,schedule=key,n=len(u),repairs=int(hits.sum()),
                             C_mean120=a.simple(-mu,u,e),C120=a.simple(risk,u,e),
                             IBS=ibs.mean(),event_RMSE=np.sqrt(err.mean()),risk=risk.mean()))
            stats[arm,key]=[a.boot(values[i],u,e,120,w)[:2] for i in range(2)]
            stats[arm,key].append((np.mean(values[2]),(w@np.mean(values[2],axis=0))/w.sum(1)))
            stats[arm,key].append((np.sqrt(np.mean(values[3],axis=1)).mean(),
                             np.sqrt(wh@np.stack(values[3]).T/wh.sum(1,keepdims=True)).mean(1)))
    scores=pd.DataFrame(rows)
    if not plan_only:
        for arm in arms:
            stats[arm,'shift_mean']=[(np.mean([stats[arm,k][i][0] for k in KEYS[1:]]),
                         np.mean([stats[arm,k][i][1] for k in KEYS[1:]],axis=0)) for i in range(4)]
        extra=scores[scores.schedule!='plan'].groupby(['arm','seed'],as_index=False)[list(METRICS)+['risk']].mean()
        extra['schedule']='shift_mean'
        scores=pd.concat([scores,extra],ignore_index=True)
    means=scores.groupby(['schedule','arm'],sort=False)[list(METRICS)+['risk']].mean()
    for (arm,key),items in stats.items():
        block=scores[scores.schedule==key].set_index(['arm','seed']).sort_index()
        for i,(val,boot) in enumerate(items):
            name=METRICS[i]
            np.testing.assert_allclose(val,means.loc[(key,arm),name],atol=1e-10)
            for ref in arms[:arms.index(arm)]:
                prior,r=stats[ref,key][i]
                if paired_draws is not None:
                    paired_draws[key,arm,ref,name] = boot-r
                lo,hi=np.quantile(boot-r,[.025,.975])
                v=block.loc[arm,name]-block.loc[ref,name]
                np.testing.assert_allclose(v.mean(),val-prior,atol=1e-10)
                group.append(dict(schedule=key,arm=arm,control=ref,metric=name,delta=val-prior,low=lo,high=hi,
                       wins=int((v>0 if i<2 else v<0).sum()),**{f'delta_{s}':v.loc[s] for s in seeds}))
    paired=pd.DataFrame(group)
    print(means.round(6).to_string())
    if dest:
        dest.mkdir(exist_ok=True,parents=True)
        scores.to_csv(dest/'scores.csv',index=False)
        means.to_csv(dest/'means.csv')
        paired.to_csv(dest/'paired.csv',index=False)
    return scores,means,paired

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--arms',nargs='+',default=['B2','B3','Local','Combined'])
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    evaluate(args.arms,args.seeds,args.save,args.plan_only)
