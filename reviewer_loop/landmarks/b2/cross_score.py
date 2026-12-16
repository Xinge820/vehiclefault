"""Change training procedure while holding all evaluation ages, histories and pairs fixed."""
import numpy as np
import torch,json,pandas as pd
import train_b2 as fit
from analyze import boot,weights,areas,load,SEEDS,ROOT,END,predictions

def compare():
    p=ROOT/'cross'
    ref,age=load('S1')
    d=np.load(p/'val100.npz')
    va=fit.base.cohort(d,'val','V2')
    w=weights(len(age))
    pred={'S1':[],'B2':[]}
    rows=[]
    for seed in SEEDS:
        path=ROOT/'fits/H120'/f'run{seed}'
        meta=json.loads((path/'verified.json').read_text())
        ck=torch.load(path/'model.pt',map_location='cpu',weights_only=True)
        assert ck['epoch']==meta['epoch'] and ck['seed']==seed and ck['width']==d['val_x'].shape[-1]
        np.testing.assert_array_equal(ck['edges'],END)
        net=fit.model(ck['width'],len(END))
        missing,extra=net.load_state_dict(ck['state'],strict=False)
        assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
        S,r,t=fit.evaluate(net,va,ck['offset'].cuda())
        del net
        torch.cuda.empty_cache()
        np.savez_compressed(p/f'run{seed}.npz',S=S,router=r,teacher=t,id=d['val_id'],epoch=ck['epoch'])
        for key in ['id','u','event']:
            np.testing.assert_array_equal(d['val_'+key],ref['val_'+key])
        pred['S1'].append(predictions('S1',seed,ref,age)[0])
        pred['B2'].append(areas(S,END))
    for name in ('C120','C_mean120'):
        c={};sim={}
        for arm,values in pred.items():
            scores=[1-S[:,-1] if name=='C120' else -m for m,_,S in values]
            c[arm],sim[arm],n=boot(scores,ref['val_u'],ref['val_event'],120,w)
            for seed,s in zip(SEEDS,scores):
                rows.append(dict(metric=name,arm=arm,seed=seed,score=fit.base.score(ref['val_u'],ref['val_event'],s),pairs=n))
        lo,hi=np.quantile(sim['B2']-sim['S1'],[.025,.975])
        rows.append(dict(metric=name,arm='B2-S1',seed='mean',score=c['B2']-c['S1'],pairs=n,lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(p/'comparison.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': compare()
