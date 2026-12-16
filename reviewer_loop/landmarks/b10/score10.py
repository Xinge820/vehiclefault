"""Paired resampling across vehicles, seeds and overlapping development schedules."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator
from fit10 import HERE, OLD, FIRST, NEW, SEEDS, CONTROLS, TRIAL, source, record, b
import score_grid as grid

a = b.a
ARMS = ('Times9','Dual9',TRIAL)
COLS = list(grid.METRICS)
BANDS = ('all','short','middle','long')
INDEX = ['schedule','band','arm','seed']


def cohorts():
    data = {}
    train = b.block('train0')
    ref = a.Surv.from_arrays(train['event'],train['u'])
    censor = CensoringDistributionEstimator().fit(ref)
    for key in b.KEYS:
        d = b.block(key,True)
        valid = d.pop('valid')
        n = valid.sum(1)
        d.pop('x')
        d['bands'] = dict(all=n>0,short=n<=12,middle=(n>12)&(n<=24),long=n>24)
        u,e = d['u'],d['event']
        d['hits'] = a.event_mask(u,e)
        d['wc'] = (e[:,None]&(u[:,None]<=a.END))/censor.predict_proba(np.minimum(u,120))[:,None]
        d['ws'] = (u[:,None]>a.END)/censor.predict_proba(a.END)
        d['n'] = n
        data[key] = d
    return data


def curves(arm,seed,key,d):
    path = source(arm,seed)/'predictions'/arm/f'run{seed}'/(key+'.npz')
    with np.load(path) as p:
        for k in ('id','age'):
            np.testing.assert_array_equal(p[k],d[k])
        if arm!='Times9':
            with np.load(OLD/'predictions/Dual9/run42'/path.name) as ref:
                np.testing.assert_array_equal(ref['teacher'],p['teacher'])
        raw = p['S']
    _,mu,S = a.areas(raw,a.END)
    ibs = a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2,a.END,axis=1)/108
    return -mu,1-S[:,-1],ibs


def values(d,mask,pred,w=None):
    u,e,h = [d[k][mask] for k in ['u','event','hits']]
    neg,risk,ibs = [x[mask] for x in pred]
    err = (-neg[h]-u[h])**2
    if not len(err):
        raise ValueError('No observed repairs in subgroup')
    point = np.array([a.simple(neg,u,e),a.simple(risk,u,e),ibs.mean(),np.sqrt(err.mean())])
    if w is None:
        return point,None
    v = w[:,mask].copy()
    wh = v[:,h]
    assert wh.sum(1).min()>0
    draws = [a.boot([r],u,e,120,v)[1] for r in (neg,risk)]
    draws += [(v@ibs)/v.sum(1),np.sqrt((wh@err)/wh.sum(1))]
    return point,np.array(draws)


def census(data):
    rows = []
    for key,d in data.items():
        early,pairs = a.matrices(d['u'],d['event'])
        for band,k in d['bands'].items():
            rows.append(dict(schedule=key,band=band,n=int(k.sum()),partial=int((k&(d['n']%4!=0)).sum()),
                             repairs=int(d['hits'][k].sum()),pairs=int(pairs[k[early]][:,k].sum()),
                             first_pairs=int(pairs[k[early]].sum()),mean_age=d['age'][k].mean(),
                             age_le110=int((d['age'][k]<=110).sum())))
    return pd.DataFrame(rows)


def unique_counts(data):
    """Count repeat vehicles across the shifted schedules without exporting IDs."""
    rows = []
    for band in BANDS:
        for kind in ('observed','repaired'):
            ids = []
            for key in b.KEYS[1:]:
                d = data[key]
                k = d['bands'][band]
                ids.append(d['id'][k if kind=='observed' else k&d['hits']])
            _,freq = np.unique(np.concatenate(ids),return_counts=True)
            rows.append(dict(band=band,kind=kind,unique=len(freq),rows=freq.sum(),
                             one=(freq==1).sum(),two=(freq==2).sum(),three=(freq==3).sum()))
    return pd.DataFrame(rows)


def metadata(arms,seeds):
    table = []
    for seed in seeds:
        ref = record('Dual9',seed)
        for arm in arms:
            m = record(arm,seed)
            assert m['arm']==arm and m['seed']==seed
            assert m['epoch']==1+np.argmax(m['history']) and m['best']==max(m['history'])
            assert m['replay_max']<=1e-6 and 6<=len(m['orders'])==len(m['history'])<=12
            n = min(len(m['orders']),len(ref['orders']))
            assert m['orders'][:n]==ref['orders'][:n]
            assert m['sha']==ref['sha'] and m['regression_weight']==ref['regression_weight']
            if arm==TRIAL:
                assert m['params']==ref['params'] and m['init']==ref['init']
                if seed in NEW:
                    assert m['initial']==ref['initial']
            table.append(dict(arm=arm,seed=seed,epoch=m['epoch'],epochs=len(m['history']),
                              plan_C120=m['best'],replay=m['replay_max'],params=m['params'],
                              batches_checked=n,initial=m.get('initial')))
    return pd.DataFrame(table)


def crossing(d,pred):
    early,pairs = a.matrices(d['u'],d['event'])
    credit = a.credit(pred[0],early,pairs)
    out=[]
    for band in BANDS[1:]:
        k = d['bands'][band]
        use = k[early]
        within = pairs[use][:,k].sum()
        total = pairs[use].sum()
        between = total-within
        first = credit[use].sum()/total
        out.append(dict(band=band,first_C=first,other_length_C=credit[use][:,~k].sum()/between,
                        contribution=first*total/pairs.sum()))
    np.testing.assert_allclose(sum(v['contribution'] for v in out),a.simple(pred[0],d['u'],d['event']))
    return out


def intervals(scores,samples,arms,seeds):
    idx = scores.set_index(INDEX).sort_index()
    rows,primary = [],[]
    rng = np.random.default_rng(8134)
    n = next(iter(samples.values())).shape[-1]
    subsets = {'all':seeds}
    if tuple(seeds)==SEEDS:
        subsets.update(original=FIRST,additional=NEW)
    for cohort,selected in subsets.items():
        size = len(selected)
        count = rng.multinomial(size,np.full(size,1/size),size=n)/size
        for band in ('all','short'):
            for control,arm in combinations(arms,2):
                raw = np.stack([np.mean([samples[key,band,arm,s]-samples[key,band,control,s]
                                         for key in b.KEYS[1:]],axis=0) for s in selected])
                point = idx.loc[('shift_mean',band,arm),COLS]-idx.loc[('shift_mean',band,control),COLS]
                for j,metric in enumerate(COLS):
                    d = point.loc[list(selected),metric].to_numpy()
                    delta = d.mean()
                    fixed = raw[:,j].mean(0)
                    lo,hi = np.quantile(fixed,[.025,.975])
                    joint = np.einsum('ij,ji->i',count,raw[:,j])
                    jl,jh = np.quantile(joint,[.025,.975])
                    wins = (d>0 if j<2 else d<0).sum()
                    row = dict(cohort=cohort,band=band,arm=arm,control=control,metric=metric,
                               delta=delta,low=lo,high=hi,joint_low=jl,joint_high=jh,
                               wins=wins,seeds=size,sd=d.std(ddof=1))
                    rows.append(row)
                    if cohort=='all' and arm==TRIAL and j==0:
                        primary.append((row,fixed))
    if primary:
        assert len(primary)==4
        x = np.stack([v for r,v in primary])
        effect = np.array([r['delta'] for r,v in primary])
        sd = x.std(1,ddof=1)
        z = (np.abs(x-effect[:,None])/sd[:,None]).max(0)
        q = np.quantile(z,.95)
        for (row,_),se in zip(primary,sd):
            row.update(sim_low=row['delta']-q*se,sim_high=row['delta']+q*se,
                       p_family=(1+(z>=abs(row['delta']/se)).sum())/(n+1))
    return pd.DataFrame(rows)


def run(arms,seeds,dest):
    dest.mkdir(exist_ok=True,parents=True)
    fitted = metadata(arms,seeds)
    data = cohorts()
    counts = census(data)
    counts.to_csv(dest/'counts.csv',index=False)
    unique_counts(data).to_csv(dest/'vehicles.csv',index=False)
    weights = grid.paired_weights(data)
    rows,samples,links = [],{},[]
    for key,d in data.items():
        for arm in arms:
            for seed in seeds:
                pred = curves(arm,seed,key,d)
                for band,k in d['bands'].items():
                    w = weights[key] if key!='plan' and band in ('all','short') else None
                    val,draw = values(d,k,pred,w)
                    rows.append(dict(schedule=key,band=band,arm=arm,seed=seed,**dict(zip(COLS,val))))
                    if draw is not None:
                        samples[key,band,arm,seed] = draw
                links.extend(dict(schedule=key,arm=arm,seed=seed,**v) for v in crossing(d,pred))
        print('Scored',key,flush=True)
    scores = pd.DataFrame(rows)
    shift = scores[scores.schedule!='plan'].groupby(INDEX[1:],as_index=False)[COLS].mean()
    scores = pd.concat([scores,shift.assign(schedule='shift_mean')],ignore_index=True)
    check = scores[(scores.schedule=='plan')&(scores.band=='all')].merge(fitted,on=['arm','seed'],validate='1:1')
    np.testing.assert_allclose(check.C120,check.plan_C120,atol=1e-10,rtol=0)
    prior = pd.read_csv(OLD/'reports/scores.csv').set_index(['schedule','arm','seed'])
    sel = scores[(scores.band=='all')&scores.arm.isin(CONTROLS)&scores.seed.isin(FIRST)]
    sel = sel.set_index(['schedule','arm','seed'])
    np.testing.assert_allclose(sel[COLS],prior.loc[sel.index,COLS],atol=1e-10,rtol=0)
    paired = intervals(scores,samples,arms,seeds)
    fitted.to_csv(dest/'verified.csv',index=False)
    pd.DataFrame(links).to_csv(dest/'first_repair.csv',index=False)
    scores.to_csv(dest/'scores.csv',index=False)
    paired.to_csv(dest/'paired.csv',index=False)
    means = scores.groupby(INDEX[:-1])[COLS].mean()
    means.to_csv(dest/'means.csv')
    scores.groupby(INDEX[:-1])[COLS].std().to_csv(dest/'sd.csv')
    print(means.loc['shift_mean'].round(6))
    print(paired[(paired.cohort=='all')&(paired.metric=='C_mean120')].round(6).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage',choices=['original','controls','reports'],default='reports')
    args = p.parse_args()
    run(ARMS if args.stage=='reports' else ARMS[:2],FIRST if args.stage=='original' else SEEDS,HERE/args.stage)
