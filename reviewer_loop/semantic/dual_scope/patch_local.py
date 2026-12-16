"""Optional preprocessing for the original Local branch only. No architecture change."""
from audit import a,b,ROOT,B2,local_summary
from src.data.preprocess_scania4class import COUNTER_COLS
from contextlib import contextmanager
import pandas as pd
import numpy as np
import torch


def patch_statistics(raw,valid):
    """raw [...,4,8] with NaNs; reset the original rolling transform at patch boundaries."""
    values=np.log1p(np.nan_to_num(raw.astype('f'),nan=0.)).astype(float)
    z=np.zeros_like(values)
    for i in range(1,4):
        use=valid[...,:i+1,None]
        count=use.sum(axis=-2)
        v=values[...,:i+1,:]
        center=(v*use).sum(-2)/np.maximum(count,1)
        sd=np.sqrt(((v-center[...,None,:])**2*use).sum(-2)/np.maximum(count-1,1))
        z[...,i,:]=np.where(count>=2,(v[...,i,:]-center)/(sd+1e-8),0.)
    # Match original backfill for the first observation, within a single patch only.
    first=valid & (valid.cumsum(-1)==1)
    z[...,:-1,:]=np.where(first[...,:-1,None],z[...,1:,:],z[...,:-1,:])
    z[np.isnan(raw)|~valid[...,None]]=0.
    return z.astype('f')


def prepare(d,part='val'):
    ids,ages=d[part+'_id'],d[part+'_age']
    age=pd.Series(ages,index=ids)
    columns=['vehicle_id','time_step',*COUNTER_COLS]
    rows=[]
    for r in pd.read_csv(ROOT.parents[2]/'datasets/scania/train_operational_readouts.csv',
                         usecols=columns,chunksize=60000):
        rows.append(r[r.time_step<=r.vehicle_id.map(age)])
    x=pd.concat(rows).sort_values(['vehicle_id','time_step']).groupby('vehicle_id').tail(32)
    k=pd.Index(ids).get_indexer(x.vehicle_id)
    j=31-x.groupby('vehicle_id').cumcount(ascending=False).to_numpy()
    raw=np.full((len(ids),32,8),np.nan,dtype='f')
    valid=np.zeros((len(ids),32),bool)
    raw[k,j]=x[COUNTER_COLS].to_numpy(dtype='f')
    valid[k,j]=True
    n=valid.sum(1)
    np.testing.assert_array_equal(n,d[part+'_valid'].sum(1))
    np.testing.assert_allclose(np.expm1(d[part+'_x'][k,j+n[k]-32,0]),x.time_step,atol=1e-4)
    raw=raw.reshape(-1,8,4,8)
    valid=valid.reshape(-1,8,4)
    z=patch_statistics(raw,valid)
    changed=raw.copy()
    changed[:,:-1]+=50
    np.testing.assert_array_equal(patch_statistics(changed,valid)[:,-1],z[:,-1])
    return torch.from_numpy(z.sum(-2)/valid.sum(-1,keepdims=True).clip(min=1)).float()


@contextmanager
def use_patch_means(enc,means,exclude_boundary):
    """Replace only the local MLP input for this specific batch."""
    cache={}
    def edges(mod,args):
        cache['v']=local_summary(args[0],'edges')
    def local(mod,args):
        v=cache['v'] if exclude_boundary else args[0].clone()
        v[:,:,-16:-8]=means
        return (v,)
    hooks=[enc.state_encoder.register_forward_pre_hook(local)]
    if exclude_boundary: hooks.append(enc.register_forward_pre_hook(edges))
    try: yield
    finally:
        for hook in hooks: hook.remove()


@torch.no_grad()
def run():
    d=np.load(B2/'data/development.npz')
    local=prepare(d).cuda()
    x,m,*_=b.base.cohort(d,'val','V2')
    u,e=d['val_u'],d['val_event']
    tr=a.Surv.from_arrays(d['train_event'],d['train_u'])
    va=a.Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    net=b.model(x.shape[2],10).eval()
    results=[]
    for seed in (42,1,2):
        folder=B2/'fits/H120'/f'run{seed}'
        ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        missing,extra=net.load_state_dict(ck['state'],strict=False)
        assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
        ref=np.load(folder/'val.npz')
        np.testing.assert_array_equal(ref['id'],d['val_id'])
        for mode in ('original','reset','strict'):
            curves=[]
            for i in range(0,len(x),b.base.BATCH):
                s=slice(i,i+b.base.BATCH)
                if mode=='original':
                    out,z=b.base.forward(net,'V2',x[s],m[s],ck['offset'].cuda())
                else:
                    with use_patch_means(net.rformer,local[s],mode=='strict'):
                        out,z=b.base.forward(net,'V2',x[s],m[s],ck['offset'].cuda())
                np.testing.assert_array_equal(out['teacher_target'].cpu().numpy(),ref['teacher'][s])
                curves.append(torch.nn.functional.logsigmoid(-z.double()).cumsum(1).exp().cpu())
            S=torch.cat(curves).numpy()
            if mode=='original': np.testing.assert_array_equal(ref['S'],S)
            row=dict(seed=seed,mode=mode,C120=a.simple(1-S[:,-1],u,e),
                    IBS=a.integrated_brier_score(tr,va,S,a.END),risk=(1-S[:,-1]).mean())
            results.append(row)
            print(row)
    table=pd.DataFrame(results)
    table.to_csv(ROOT/'local.csv',index=False)
    print(table.groupby('mode').mean().to_string())

if __name__=='__main__': run()
