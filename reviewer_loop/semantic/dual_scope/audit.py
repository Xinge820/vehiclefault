"""Interventions on unmodified B2 H120 weights. No training or new inputs."""
import sys, json, hashlib
from pathlib import Path
from contextlib import contextmanager
import torch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
B2=ROOT.parents[1]/'landmarks/b2'
sys.path.insert(0,str(B2))
import train_b2 as b
import analyze as a
assert Path(a.__file__).resolve().parent==B2
from sksurv.nonparametric import CensoringDistributionEstimator

def local_summary(x,mode='within'):
    # Select only pairs internal to a patch. Keep the original mean for age and specs.
    valid=x[:,:,0]>=0
    inside=valid & torch.nn.functional.pad(valid[:,:,:-1],(1,0),value=False)
    def pool(mask):
        return x.masked_fill(~mask[:,:,None,:],0).sum(-1)/mask.sum(-1,keepdim=True).clamp_min(1)
    v=pool(valid)
    interval=pool(inside)
    if mode in ('within','edges'):
        v[:,:,1:99]=interval[:,:,1:99]
        v[:,:,-8:]=interval[:,:,-8:]
    if mode in ('within','rolling_off'):
        v[:,:,-16:-8]=0 # 20-readout rolling channels
    return v

@contextmanager
def intervene(net,global_mode,local_mode):
    enc=net.rformer
    hooks=[]
    if global_mode in ('self','others'):
        def mask(module,args,kw):
            pad=kw['src_key_padding_mask'].bool()
            n=pad.shape[1]
            eye=torch.eye(n,device=pad.device,dtype=torch.bool)[None]
            # Leave padded queries alone and avoid empty rows in 1-patch histories.
            visible=(~pad)[:,:,None] & ((~pad).sum(1)>1)[:,None,None]
            blocked=(eye if global_mode=='others' else ~eye) & visible
            kw['mask']=blocked.repeat_interleave(module.layers[0].self_attn.num_heads,dim=0)
            kw['is_causal']=False
            return args,kw
        hooks.append(enc.dynamic_tf.register_forward_pre_hook(mask,with_kwargs=True))
    if local_mode=='none':
        hooks.append(enc.state_encoder.register_forward_hook(lambda mod,args,res:torch.zeros_like(res)))
    if local_mode in ('within','edges','rolling_off'):
        cache={}
        def grab(module,args):
            cache['mean']=local_summary(args[0],local_mode)
        hooks.append(enc.register_forward_pre_hook(grab))
        hooks.append(enc.state_encoder.register_forward_pre_hook(lambda mod,args:(cache['mean'],)))
    try:
        yield
    finally:
        for h in hooks:h.remove()

@torch.no_grad()
def run():
    data=B2/'data/development.npz'
    digest=hashlib.sha256(data.read_bytes()).hexdigest()
    d=np.load(data)
    u,e=d['val_u'],d['val_event']
    tr=a.Surv.from_arrays(d['train_event'],d['train_u'])
    va=a.Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    batch=b.base.cohort(d,'val','V2')
    net=b.model(d['val_x'].shape[-1],10)
    results=[]
    curves={}
    for seed in (42,1,2):
        folder=B2/'fits/H120'/f'run{seed}'
        meta=json.loads((folder/'verified.json').read_text())
        assert digest==meta['data_sha256']
        ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        missing,extra=net.load_state_dict(ck['state'],strict=False)
        assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
        ref=np.load(folder/'val.npz')
        np.testing.assert_array_equal(ref['id'],d['val_id'])
        for g,l in [('all','mean'),('all','none'),('self','mean'),('self','none'),
                    ('others','mean'),('all','within'),('others','within'),
                    ('all','edges'),('all','rolling_off')]:
            with intervene(net,g,l):
                S,r,t=b.evaluate(net,batch,ck['offset'].cuda())
            np.testing.assert_array_equal(t,ref['teacher'])
            if (g,l)==('all','mean'):
                np.testing.assert_allclose(S,ref['S'],atol=1e-5,rtol=1e-4)
                np.testing.assert_array_equal(r,ref['router'])
                print('verified',seed,abs(S-ref['S']).max())
            risk=1-S[:,-1]
            row=dict(seed=seed,global_keys=g,local=l,C120=a.simple(risk,u,e),
                     IBS=a.integrated_brier_score(tr,va,S,a.END),
                     changed_routes=int((r!=ref['router']).sum()),
                     abs_risk_change=abs(S[:,-1]-ref['S'][:,-1]).mean())
            print(row)
            results.append(row)
            curves.setdefault((g,l),[]).append(S)
    scores=pd.DataFrame(results)
    scores.to_csv(ROOT/'scores.csv',index=False)
    summary=scores.groupby(['global_keys','local'],sort=False).mean().drop(columns=['seed'])
    print(summary.to_string())
    summary.to_csv(ROOT/'means.csv')
    # Matched resampling of the same vehicles, averaged over seeds, training censoring fixed.
    w=a.weights(len(u))
    G=CensoringDistributionEstimator().fit(tr)
    case=(e[:,None]&(u[:,None]<=a.END))/G.predict_proba(np.minimum(u,120))[:,None]
    control=(u[:,None]>a.END)/G.predict_proba(a.END)
    boot={}
    for key,ss in curves.items():
        c,cs,_=a.boot([1-s[:,-1] for s in ss],u,e,120.,w)
        err=np.mean([case*s**2+control*(1-s)**2 for s in ss],axis=0)
        v=a.trapezoid(err,a.END,axis=1)/108.
        np.testing.assert_allclose(v.mean(),summary.loc[key,'IBS'])
        boot[key]=np.stack([cs,w@v/len(u)])
    rows=[]
    for key in list(curves)[1:]+['interaction']:
        def contrast(arr):
            if key=='interaction':
                return arr['all','mean']-arr['all','none']-arr['self','mean']+arr['self','none']
            return arr[key]-arr['all','mean']
        point=contrast({k:summary.loc[k,['C120','IBS']].to_numpy() for k in curves})
        for label,delta,samples in zip(('C120','IBS'),point,contrast(boot)):
            lo,hi=np.quantile(samples,[.025,.975])
            rows.append(dict(condition='_'.join(key) if isinstance(key,tuple) else key,
                             metric=label,delta=delta,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(ROOT/'paired.csv',index=False)

if __name__=='__main__': run()
