"""Frozen B2 model checks. Read models once, never fit, resample endpoints or select epochs."""
from cuts import ROOT,B2,np,pd
import json,hashlib
import train_b2 as fit
import analyze as metrics
import torch

CONFIG=('plan','delay12','shift1','shift2','shift3')
def load():
    d={}
    for k in CONFIG:
        src=B2/'data/development.npz' if k=='plan' else ROOT/(k+'.npz')
        f=pd.read_csv(ROOT/(k+'_ledger.csv'),index_col='vehicle_id')
        with np.load(src) as raw:
            x={i:raw[i] for i in raw.files if i.startswith('val_')}
        for name,v in [('id',f.index),('u',f.U),('event',f.event),('age',f.age)]:
            np.testing.assert_array_equal(x['val_'+name],v)
        assert len(set(x['val_id']))==len(f)
        np.testing.assert_array_equal(x['val_valid'].sum(1),np.minimum(f.n,32))
        d[k]=x
    return d

@torch.no_grad()
def replay(d):
    sha=hashlib.sha256((B2/'data/development.npz').read_bytes()).hexdigest()
    va={k:fit.base.cohort(x,'val','V2') for k,x in d.items()}
    for seed in metrics.SEEDS:
        folder=B2/'fits/H120'/f'run{seed}'
        info=json.loads((folder/'verified.json').read_text())
        assert info['data_sha256']==sha
        ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        assert ck['epoch']==info['epoch'] and ck['seed']==seed
        np.testing.assert_array_equal(ck['edges'],metrics.END)
        net=fit.model(ck['width'],len(metrics.END))
        missing,extra=net.load_state_dict(ck['state'],strict=False)
        assert not extra and all(i.startswith('sem_encoder.backbone.') for i in missing)
        predictions={}
        for k,x in va.items():
            s,r,t=fit.evaluate(net,x,ck['offset'].cuda())
            if k=='plan':
                base=np.load(folder/'val.npz')
                np.testing.assert_array_equal(base['id'],d[k]['val_id'])
                np.testing.assert_array_equal(base['router'],r)
                np.testing.assert_array_equal(base['teacher'],t)
                np.testing.assert_allclose(base['S'],s,atol=1e-5,rtol=1e-4)
                print('Anchor replay',seed,ck['epoch'],abs(base['S']-s).max())
            predictions[k]=s
            predictions[k+'_id']=d[k]['val_id']
        np.savez_compressed(ROOT/f'frozen_{seed}.npz',**predictions)
        del net
        torch.cuda.empty_cache()

def measure(d):
    stats=[]; scores=[]; boot={}
    pred={s:np.load(ROOT/f'frozen_{s}.npz') for s in metrics.SEEDS}
    for rule in ['plan','plan_paired',*CONFIG[1:]]:
        k='plan' if rule=='plan_paired' else rule
        ids=d[k]['val_id']
        ix=np.arange(len(ids))
        if rule=='plan_paired':
            ix=pd.Index(ids).get_indexer(d['delay12']['val_id'])
            assert (ix>=0).all()
            for key in ['val_id','val_age','val_u','val_event']:
                np.testing.assert_array_equal(d[k][key][ix],d['delay12'][key])
        u=d[k]['val_u'][ix]
        e=d[k]['val_event'][ix]
        w=metrics.weights(len(u))
        risks=[]
        for seed,z in pred.items():
            np.testing.assert_array_equal(z[k+'_id'],ids)
            _,mu,_=metrics.areas(z[k][ix],metrics.END)
            risks.append(-mu)
            scores.append(dict(rule=rule,seed=seed,C=metrics.simple(-mu,u,e)))
        c,s,n=metrics.boot(risks,u,e,120,w)
        low,high=np.quantile(s,[.025,.975])
        boot[rule]=(c,s,n)
        stats.append(dict(rule=rule,vehicles=len(u),repairs=int((e&(u<=120)).sum()),pairs=n,C=c,lo=low,hi=high))
    c,s,n=boot['delay12']; ref,r,m=boot['plan_paired']
    assert n==m
    lo,hi=np.quantile(s-r,[.025,.975])
    stats.append(dict(rule='delay12_minus_plan_paired',vehicles=len(d['delay12']['val_id']),pairs=n,C=c-ref,lo=lo,hi=hi))
    np.testing.assert_allclose(boot['plan'][0],.7669654250654667,atol=1e-6)
    pd.DataFrame(scores).to_csv(ROOT/'seeds.csv',index=False)
    frame=pd.DataFrame(stats)
    frame.to_csv(ROOT/'estimates.csv',index=False)
    print(frame.to_string(index=False))
if __name__=='__main__':
    data=load()
    replay(data)
    measure(data)
