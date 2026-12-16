"""Paired validation assessment using the original B2 evaluator and training censoring distribution."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
from sksurv.metrics import integrated_brier_score
ROOT=Path(__file__).resolve().parent
B2=ROOT.parent/'b2'
sys.path.insert(0,str(B2))
import analyze as a
ARMS={'B2':B2,**{k:ROOT/k for k in ['rank','levels','both','rotate']}}

def digest_map():
    sha=hashlib.sha256((B2/'data/development.npz').read_bytes())
    base=sha.hexdigest()
    alt=hashlib.sha256(sha.digest())
    for j in range(1,4):
        alt.update((ROOT/'calendar'/f'fold{j}.npz').read_bytes())
    sha.update((ROOT/'extra.npz').read_bytes())
    return dict(B2=base,rank=base,levels=sha.hexdigest(),both=sha.hexdigest(),rotate=alt.hexdigest())

def results(arms):
    d=np.load(B2/'data/development.npz')
    ids,age,u,e=(d['val_'+k] for k in ['id','age','u','event'])
    train=Surv.from_arrays(d['train_event'],d['train_u'])
    val=Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    G=CensoringDistributionEstimator().fit(train)
    g=G.predict_proba(a.END)
    gt=G.predict_proba(np.minimum(u,120))
    assert np.all(g>0) and np.all(gt>0)
    ix,pair=a.matrices(u,e)
    assert len(ids)==2941 and len(ix)==146 and pair.sum()==330702
    w=a.weights(len(ids))
    hashes=digest_map()
    support=pd.read_csv(ROOT/'calendar/support.csv')
    meta={}; stats=[]; boot={}; bands=[]; teachers={}; matrices={}
    for name in arms:
        risk=[]; endrisk=[]; ibs=[]; meta[name]={}
        for seed in a.SEEDS:
            folder=ARMS[name]/'fits/H120'/f'run{seed}'
            m=json.loads((folder/'verified.json').read_text())
            assert (folder/'model.pt').is_file() and m['seed']==seed
            assert m['data_sha256']==hashes[name] and m['nval']==len(ids)
            assert np.argmax(m['history'])+1==m['epoch'] and m['replay_max']<.00011
            meta[name][seed]=m
            pred=np.load(folder/'val.npz')
            for k,v in [('age',age),('id',ids),('edges',a.END),('epoch',m['epoch'])]:
                np.testing.assert_array_equal(pred[k],v)
            if name=='B2':
                teachers[seed]=pred['teacher']
            else:
                np.testing.assert_array_equal(pred['teacher'],teachers[seed])
                prior=meta['B2'][seed]
                k=1 if name=='rotate' else min(len(m['orders']),len(prior['orders']))
                assert m['orders'][:k]==prior['orders'][:k]
                if name=='rotate':
                    counts=support.n.tolist()
                    assert m['training_n']==(counts*3)[:len(m['orders'])]
                    np.testing.assert_allclose(m['history'][0],prior['history'][0],atol=1e-5)
                mate='levels' if name=='both' else 'B2'
                if name!='levels': assert m['initial']==meta[mate][seed]['initial']
            _,mu,S=a.areas(pred['S'],pred['edges'])
            risk.append(-mu)
            endrisk.append(1-S[:,-1])
            err=(e[:,None]&(u[:,None]<=a.END))*S**2/gt[:,None]+(u[:,None]>a.END)*(1-S)**2/g
            ibs.append(a.trapezoid(err,a.END,axis=1)/108)
            b=integrated_brier_score(train,val,S,a.END)
            np.testing.assert_allclose(b,ibs[-1].mean(),rtol=1e-10)
            c=a.simple(endrisk[-1],u,e)
            np.testing.assert_allclose(c,m['best'])
            seen=support.iloc[min(3,m['epoch']-1) if name=='rotate' else 0]
            stats.append(dict(arm=name,seed=seed,epoch=m['epoch'],training_cars=int(seen.unique_cars),
                              training_hit_cars=int(seen.unique_hits),C_mean120=a.simple(-mu,u,e),C120=c,
                              IBS=b,mean_risk=endrisk[-1].mean(),replay_error=m['replay_max']))
        matrices[name]=np.mean([a.credit(r,ix,pair) for r in risk],axis=0)
        c,cb,n=a.boot(risk,u,e,120,w)
        z,zb,_=a.boot(endrisk,u,e,120,w)
        b=np.mean(ibs,axis=0)
        boot[name]={'C_mean120':(c,cb),'C120':(z,zb),'IBS':(b.mean(),w@b/len(ids))}
        print(name,round(c,6),round(z,6),round(b.mean(),6),flush=True)
        for label,mask in [('60-<110',age<110),('110-<160',(age>=110)&(age<160)),('160-210',age>=160)]:
            p=pair & mask[ix,None] & mask[None,:]
            bands.append(dict(arm=name,band=label,n=int(mask.sum()),events=int(mask[ix].sum()),pairs=p.sum(),
                              C_mean120=matrices[name][p].mean()))
    scores=pd.DataFrame(stats)
    base=pd.read_csv(B2/'scores.csv').query("arm=='H120'")
    for col in ['C_mean120','C120','IBS']:
        np.testing.assert_allclose(scores[scores.arm=='B2'][col],base['IBS12_120' if col=='IBS' else col])
    table=[]; contrasts=[]
    for name,items in boot.items():
        for label,(est,reps) in items.items():
            v=scores[scores.arm==name][label]
            np.testing.assert_allclose(est,v.mean())
            low,high=np.quantile(reps,[.025,.975])
            table.append(dict(arm=name,metric=label,mean=est,sd=v.std(),lo=low,hi=high))
            if name=='B2': continue
            for other in (['B2','levels','rank'] if name=='both' else ['B2']):
                prev,b0=boot[other][label]
                lo,hi=np.quantile(reps-b0,[.025,.975])
                contrasts.append(dict(arm=name,reference=other,metric=label,delta=est-prev,lo=lo,hi=hi))
    # Where would ranking corrections actually have to come from?
    gaps=[]
    for name,mat in matrices.items():
        diff=mat-matrices['B2']
        for lbl,early in [('all',u[ix]>0),('0-12',u[ix]<=12),('12-48',(u[ix]>12)&(u[ix]<=48)),('48-120',u[ix]>48)]:
            p=pair&early[:,None]
            gaps.append(dict(arm=name,earlier_event=lbl,repairs=sum(early),pairs=p.sum(),C=mat[p].mean(),
                             missed_credit=(1-mat[p]).sum(),net_gain=diff[p].sum(),to_090=.90*p.sum()-mat[p].sum()))
    return dict(scores=scores,summary=pd.DataFrame(table),paired=pd.DataFrame(contrasts),
                bands=pd.DataFrame(bands),gaps=pd.DataFrame(gaps))

if __name__=='__main__':
    frames=results(list(ARMS))
    for name,frame in frames.items():
        frame.to_csv(ROOT/(name+'.csv'),index=False)
    print(frames['paired'].to_string(index=False))
