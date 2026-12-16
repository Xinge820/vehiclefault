"""Changes by vehicle and by comparable pair on the B2 development set."""
import sys,argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
B2=HERE.parents[2]/'landmarks/b2'
sys.path.insert(0,str(B2))
import analyze as a

def folder(arm,seed):
    return {'Base':B2,'LA':HERE.parent/'trained'/'LA'}.get(arm,HERE/arm)/'fits/H120'/f'run{seed}'

def evaluate(arms,seeds,save):
    file=B2/'data/development.npz'
    d=np.load(file)
    sha=hashlib.sha256(file.read_bytes()).hexdigest()
    u,e=d['val_u'],d['val_event']
    n=len(u)
    hits=e&(u<=120)
    train=a.Surv.from_arrays(d['train_event'],d['train_u'])
    val=a.Surv.from_arrays(hits,np.minimum(u,121.))
    G=CensoringDistributionEstimator().fit(train)
    wc=(e[:,None]&(u[:,None]<=a.END))/G.predict_proba(np.minimum(u,120))[:,None]
    ws=(u[:,None]>a.END)/G.predict_proba(a.END)
    w=a.weights(n)
    idx,pairs=a.matrices(u,e)
    rows=[];summaries={};risks={};deltas=[];agreements=[];disagreements=[]
    for arm in arms:
        metrics=[]
        for seed in seeds:
            path=folder(arm,seed)
            base=folder('Base',seed)
            meta=json.loads((path/'verified.json').read_text())
            ref=json.loads((base/'verified.json').read_text())
            if arm=='Init':
                scale=json.loads((HERE/'Init'/f'init{seed}.json').read_text())
                assert scale['initial']==ref['initial'] and scale['adjusted']==meta['initial']
                assert scale['ntrain']==len(d['train_id'])
                np.testing.assert_allclose(scale['G_init'],scale['L_rescaled'],rtol=5e-5)
            else:
                assert meta['initial']==ref['initial']
            assert meta['data_sha256']==sha and meta['replay_max']<1e-4
            assert meta['seed']==seed and meta['epoch']==np.argmax(meta['history'])+1
            shared=min(len(meta['orders']),len(ref['orders']))
            assert shared>=6 and meta['orders'][:shared]==ref['orders'][:shared]
            with np.load(path/'val.npz') as p,np.load(base/'val.npz') as q:
                np.testing.assert_array_equal(p['id'],d['val_id'])
                np.testing.assert_array_equal(p['age'],d['val_age'])
                np.testing.assert_array_equal(p['edges'],a.END)
                np.testing.assert_array_equal(p['teacher'],q['teacher'])
                _,mu,S=a.areas(p['S'],p['edges'])
                match=(p['router']==p['teacher']).mean()
                counts=np.bincount(p['router'].astype(int).ravel(),minlength=3)
            risk=1-S[:,-1]
            ibs=a.trapezoid(wc*S**2+ws*(1-S)**2,a.END,axis=1)/108
            np.testing.assert_allclose(ibs.mean(),a.integrated_brier_score(train,val,S,a.END))
            c=a.simple(risk,u,e)
            np.testing.assert_allclose(c,meta['best'])
            err=mu[hits]-u[hits]
            risks[arm,seed]=risk
            metrics.append((risk,ibs,-mu,err))
            rows.append(dict(arm=arm,seed=seed,epoch=meta['epoch'],trained=len(meta['orders']),
                             C120=c,IBS=ibs.mean(),C_mean120=a.simple(-mu,u,e),
                             event_RMSE=np.sqrt(np.mean(err**2)),mean_risk=risk.mean(),
                             teacher_agreement=match,route0=counts[0],route1=counts[1],route2=counts[2]))
        dist={}
        for i,key in enumerate(('C120','IBS','C_mean120','event_RMSE')):
            values=[p[i] for p in metrics]
            if key=='IBS':
                avg=np.mean(values,axis=0)
                dist[key]=avg.mean(),w@avg/n
            elif key=='event_RMSE':
                avg=np.square(values)
                wh=w[:,hits]
                dist[key]=np.sqrt(avg.mean(1)).mean(),np.sqrt(wh@avg.T/wh.sum(1,keepdims=True)).mean(1)
            else:
                avg,reps,_=a.boot(values,u,e,120.,w)
                dist[key]=avg,reps
        summaries[arm]=dist
    scores=pd.DataFrame(rows)
    means=scores.groupby('arm',sort=False)[['C120','IBS','C_mean120','event_RMSE','mean_risk','teacher_agreement']].mean()
    for arm in arms:
        for control in arms:
            if control not in ('G','L','Base') or arm==control or arm in ('G','L'): continue
            for key,(avg,reps) in summaries[arm].items():
                ref,boot=summaries[control][key]
                low,high=np.quantile(reps-boot,[.025,.975])
                diff=scores.loc[scores.arm==arm,key].to_numpy()-scores.loc[scores.arm==control,key].to_numpy()
                np.testing.assert_allclose(avg-ref,diff.mean(),atol=1e-12)
                better=(diff>0) if key.startswith('C') else (diff<0)
                deltas.append(dict(arm=arm,control=control,metric=key,delta=avg-ref,low=low,high=high,
                                   favorable_seeds=int(better.sum()),**{f'delta_{s}':v for s,v in zip(seeds,diff)}))
    if 'G' in arms and 'L' in arms:
        for seed in seeds:
            def credit(arm):
                return a.credit(risks[arm,seed],idx,pairs)[pairs]
            g,l=credit('G'),credit('L')
            agreements.append(dict(seed=seed,pairs=len(g),risk_rank_correlation=spearmanr(risks['G',seed],risks['L',seed]).statistic,
                   G_only=int(((g==1)&(l==0)).sum()),L_only=int(((l==1)&(g==0)).sum()),
                   both_right=int(((l==1)&(g==1)).sum()),both_wrong=int(((l==0)&(g==0)).sum()),
                   ties=int(((l==.5)|(g==.5)).sum())))
            for arm in arms:
                if arm in ('G','L'): continue
                c=credit(arm)
                delta=c-g
                masks={'only_L_right':(l==1)&(g==0),'only_G_right':(g==1)&(l==0),
                       'both_wrong':(g==0)&(l==0),'both_right':(g==1)&(l==1),'any_tie':(l==.5)|(g==.5)}
                assert (sum(v.astype(int) for v in masks.values())==1).all()
                for label,m in masks.items():
                    disagreements.append(dict(seed=seed,arm=arm,condition=label,pairs=int(m.sum()),
                             mean_credit=c[m].mean() if m.any() else np.nan,
                             gained_vs_G=delta[m].sum(),contribution=delta[m].sum()/len(c)))
                per_seed=scores[scores.seed==seed].set_index('arm').C120
                np.testing.assert_allclose(delta.mean(),per_seed[arm]-per_seed['G'],atol=1e-12)
    print(means.to_string())
    paired=pd.DataFrame(deltas)
    if len(paired): print(paired[paired.metric.isin(('C120','IBS'))].to_string(index=False))
    if save:
        dest=HERE/'reports'
        dest.mkdir(exist_ok=True)
        for name,df in [('scores',scores),('means',means.reset_index()),('paired',paired),
                        ('overlap',pd.DataFrame(agreements)),('pairs',pd.DataFrame(disagreements))]:
            df.to_csv(dest/(name+'.csv'),index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[42,1,2])
    p.add_argument('--arms',nargs='+',default=['G','L','Base','Mask','Init','LA'])
    p.add_argument('--save',action='store_true')
    arg=p.parse_args()
    evaluate(arg.arms,arg.seeds,arg.save)
