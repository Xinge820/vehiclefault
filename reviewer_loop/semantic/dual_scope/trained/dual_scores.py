"""Vehicle-paired comparisons, conditional on the trained seeds."""
from pathlib import Path
import argparse,sys,json,hashlib
import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator,kaplan_meier_estimator
HERE=Path(__file__).resolve().parent
B2=HERE.parents[2]/'landmarks'/'b2'
sys.path.insert(0,str(B2))
import analyze as a
DATA=B2/'data/development.npz'
ARMS=['Base','L','A','LA','D']


def folder(arm,seed):
    return (B2 if arm=='Base' else HERE/arm)/'fits'/'H120'/f'run{seed}'


def verified(arm,seed,sha,d):
    root=folder(arm,seed)
    orig=folder('Base',seed)
    meta=json.loads((root/'verified.json').read_text())
    ref=json.loads((orig/'verified.json').read_text())
    assert meta['initial']==ref['initial'] and meta['width']==202 and meta['seed']==seed
    assert meta['data_sha256']==sha and meta['replay_max']<1e-4
    n=min(len(ref['orders']),len(meta['orders']))
    assert n>=6 and ref['orders'][:n]==meta['orders'][:n]
    assert np.argmax(meta['history'])+1==meta['epoch']
    with np.load(root/'val.npz') as p,np.load(orig/'val.npz') as old:
        np.testing.assert_array_equal(p['id'],d['val_id'])
        np.testing.assert_array_equal(p['age'],d['val_age'])
        np.testing.assert_array_equal(p['edges'],a.END)
        np.testing.assert_array_equal(p['teacher'],old['teacher'])
        assert int(p['epoch'])==meta['epoch']
        _,mu,S=a.areas(p['S'],p['edges'])
        return meta,mu,S,p['router'],p['teacher'],old['router']


def run(arms,seeds,save=None):
    d=np.load(DATA)
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    u,e,age=d['val_u'],d['val_event'],d['val_age']
    n=len(u)
    hit=e&(u<=120)
    assert n==2941 and hit.sum()==146
    y=a.Surv.from_arrays(d['train_event'],d['train_u'])
    v=a.Surv.from_arrays(hit,np.minimum(u,121.))
    G=CensoringDistributionEstimator().fit(y)
    case=(e[:,None]&(u[:,None]<=a.END))/G.predict_proba(np.minimum(u,120))[:,None]
    control=(u[:,None]>a.END)/G.predict_proba(a.END)
    km_t,km_s=kaplan_meier_estimator(e,u)
    km=1-km_s[km_t<=120][-1]
    rows=[]; per_t=[]; by_age=[]; distributions={}; contrasts=[]; per_seed=[]
    w=a.weights(n)
    for arm in arms:
        preds=[]
        for seed in seeds:
            meta,mu,S,r,t,orig=verified(arm,seed,sha,d)
            err=case*S**2+control*(1-S)**2
            ibs=a.trapezoid(err,a.END,axis=1)/108
            np.testing.assert_allclose(ibs.mean(),a.integrated_brier_score(y,v,S,a.END))
            risk=1-S[:,-1]
            c=a.simple(risk,u,e)
            np.testing.assert_allclose(c,meta['best'])
            delta=(mu-u)[hit]
            rows.append(dict(arm=arm,seed=seed,selected=meta['epoch'],epochs=len(meta['orders']),
                C120=c,IBS=ibs.mean(),C_mean120=a.simple(-mu,u,e),event_rmse=np.sqrt(np.mean(delta**2)),
                event_mae=np.abs(delta).mean(),avg_risk=risk.mean(),km120=km,
                teacher_agreement=np.mean(r==t),changed_routes=int((r!=orig).sum()),
                route0=int((r==0).sum()),route1=int((r==1).sum()),route2=int((r==2).sum())))
            for j,end in enumerate(a.END):
                per_t.append(dict(arm=arm,seed=seed,t=end,brier=err[:,j].mean(),risk=(1-S[:,j]).mean()))
            for lo,hi in [(60,110),(110,160),(160,211)]:
                band=(age>=lo)&(age<hi)
                by_age.append(dict(arm=arm,seed=seed,from_age=lo,n=band.sum(),events=hit[band].sum(),
                         C120=a.simple(risk[band],u[band],e[band]),IBS_contribution=ibs[band].sum()/n))
            preds.append((risk,ibs,-mu,delta))
        dist={}
        for j,key in enumerate(['C120','IBS','C_mean120','event_rmse']):
            values=[p[j] for p in preds]
            if key=='IBS':
                avg=np.mean(values,axis=0)
                dist[key]=avg.mean(),(w@avg)/n
            elif key=='event_rmse':
                boot=np.sqrt((w[:,hit]@np.square(values).T)/w[:,hit].sum(axis=1,keepdims=True))
                dist[key]=np.sqrt(np.square(values).mean(1)).mean(),boot.mean(1)
            else:
                value,boot,_=a.boot(values,u,e,120,w)
                dist[key]=value,boot
        distributions[arm]=dist
    df=pd.DataFrame(rows)
    target=['C120','IBS','C_mean120','event_rmse','event_mae','avg_risk','km120','teacher_agreement','changed_routes']
    means=df.groupby('arm',sort=False)[target].mean()
    sd=df.groupby('arm',sort=False)[target].std()
    pairs=[(arm+'-Base',{arm:1,'Base':-1}) for arm in arms if arm!='Base']
    if {'L','A','LA'}.issubset(arms):
        pairs+=[('LA-L',{'LA':1,'L':-1}),('LA-A',{'LA':1,'A':-1}),
                ('interaction',{'LA':1,'L':-1,'A':-1,'Base':1})]
    for label,terms in pairs:
        for key in distributions['Base']:
            pts,draws=[sum(sign*distributions[name][key][i] for name,sign in terms.items()) for i in (0,1)]
            changes=sum(sign*df[df.arm==name].set_index('seed')[key] for name,sign in terms.items())
            np.testing.assert_allclose(pts,changes.mean(),atol=1e-12)
            low,high=np.quantile(draws,[.025,.975])
            contrasts.append(dict(contrast=label,metric=key,delta=pts,low=low,high=high,
                     favorable_seeds=int(((changes>0) if key.startswith('C') else (changes<0)).sum())))
            for seed,diff in changes.items():
                per_seed.append(dict(contrast=label,metric=key,seed=seed,delta=diff))
    out=pd.DataFrame(contrasts)
    print(means.to_string())
    if len(out): print(out[out.metric.isin(['C120','IBS'])].to_string(index=False))
    if save:
        path=HERE/save
        path.mkdir(exist_ok=True)
        for file,table in [('scores',df),('means',means.reset_index()),('sd',sd.reset_index()),
                           ('paired',out),('differences',pd.DataFrame(per_seed)),('time',pd.DataFrame(per_t)),
                           ('age',pd.DataFrame(by_age))]:
            table.to_csv(path/(file+'.csv'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS[1:],default=ARMS[1:])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,1,2])
    p.add_argument('--save')
    opts=p.parse_args()
    run(['Base']+opts.arms,opts.seeds,opts.save)
