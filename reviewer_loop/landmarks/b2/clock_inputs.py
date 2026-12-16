"""Additional implementation check, seed 42. Preserve the histogram and counter locations."""
import numpy as np
import json, hashlib
from pathlib import Path
import train_b2 as fit
from analyze import areas,boot,weights
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'clock_inputs'

def modified(d):
    x={key:d[key] for key in d.files if not key.endswith('_x')}
    for part in ['train','val']:
        raw=d[part+'_x']
        age=d[part+'_age']
        n=d[part+'_valid'].sum(1)
        last=np.expm1(raw[np.arange(len(n)),n-1,0].astype(float))
        lag=(age-last).round(3)
        np.testing.assert_allclose(lag,d[part+'_timing'][:,2],atol=.0001)
        extra=np.column_stack([age,np.log1p(lag)])
        if part=='train':
            center=extra.mean(0); scale=extra.std(0)
            (OUT/'scaler.json').write_text(json.dumps(dict(mean=center.tolist(),std=scale.tolist())))
        val=((extra-center)/scale).astype('f')
        inject=val[:,None,:]*x[part+'_valid'][:,:,None]
        result=np.concatenate([raw[:,:,:-16],inject,raw[:,:,-16:]],axis=2)
        assert np.isfinite(result).all() and not result[~x[part+'_valid']].any()
        x[part+'_x']=result
    return x

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    fit.HERE=OUT
    src=ROOT/'data/development.npz'
    x=modified(np.load(src))
    tr,va=[fit.base.cohort(x,part,'V2') for part in ('train','val')]
    fit.run(x,tr,va,'H120',42,x['train_x'].shape[-1],hashlib.sha256(src.read_bytes()).hexdigest())
    arms=[]
    for path in [ROOT,OUT]:
        folder=path/'fits/H120/run42'
        pred=np.load(folder/'val.npz')
        meta=json.loads((folder/'verified.json').read_text())
        np.testing.assert_array_equal(pred['id'],x['val_id'])
        if path==ROOT: initial=meta; teacher=pred['teacher']
        else:
            k=min(len(initial['orders']),len(meta['orders']))
            assert initial['orders'][:k]==meta['orders'][:k]
            np.testing.assert_array_equal(teacher,pred['teacher'])
        mu,_,S=areas(pred['S'],pred['edges'])
        arms.append([1-S[:,-1],-mu])
    w=weights(len(x['val_id']))
    rows=[]
    for j,k in enumerate(['C120','C_mean120']):
        (c,s,n),(b,t,_)= [boot([r[j]],x['val_u'],x['val_event'],120,w) for r in arms]
        lo,hi=np.quantile(t-s,[.025,.975])
        rows.append(dict(metric=k,base=c,with_age_and_lag=b,delta=b-c,lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
