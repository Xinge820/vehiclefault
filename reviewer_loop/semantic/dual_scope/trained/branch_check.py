"""Fresh B2 batch reconstruction, full replay and fusion-input diagnostics."""
from contextlib import contextmanager
import argparse
import torch
import numpy as np
import pandas as pd
from fit import HERE,DATA,a,b,SEEDS,cache_inputs,use_patch_means
from dual_scores import ARMS,folder
from scania import canonicalize


def load(net,arm,seed):
    where=folder(arm,seed)
    assert (where/'verified.json').is_file()
    ck=torch.load(where/'model.pt',map_location='cpu',weights_only=True)
    assert ck['age_schedule']=='B2' and ck['seed']==seed and ck['width']==202
    missing,extra=net.load_state_dict(ck['state'],strict=False)
    assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
    return net.eval(),ck['offset'].cuda()


@contextmanager
def intervention(net,mode):
    if mode=='full':
        yield
        return
    def mute(module,args):
        g,l=args
        if mode=='mute_local':
            return g,torch.zeros_like(l)
        if mode=='mute_global':
            return torch.zeros_like(g),l
        raise KeyError(mode)
    h=net.rformer.fusion_layer.register_forward_pre_hook(mute)
    try:
        yield
    finally:
        h.remove()


@torch.inference_mode()
def predict(net,offset,rows,valid,local=None):
    """Chronological preprocessed B2 inputs. Pass aligned local counter means only for L and LA."""
    if rows.shape[1:]!=(32,202) or valid.shape!=rows.shape[:2] or valid.dtype!=np.bool_:
        raise ValueError('Need the original B2 features and valid-row mask')
    if local is not None and local.shape!=(len(rows),8,8):
        raise ValueError('Expected eight within-patch means per patch')
    curves=[]; routes=[]
    for i in range(0,len(rows),b.base.BATCH):
        s=slice(i,i+b.base.BATCH)
        x,m=canonicalize(torch.as_tensor(rows[s],device='cuda'),torch.as_tensor(valid[s],device='cuda'))
        if local is None:
            out,z=b.base.forward(net,'V2',x,m,offset)
        else:
            with use_patch_means(net.rformer,local[s].to(x.device),exclude_boundary=True):
                out,z=b.base.forward(net,'V2',x,m,offset)
        curves.append(torch.nn.functional.logsigmoid(-z.double()).cumsum(1).exp().cpu())
        routes.append(out['top1'].cpu())
    return torch.cat(curves).numpy(),torch.cat(routes).numpy()


def run(arms):
    d=np.load(DATA)
    local=cache_inputs(d)['val']
    rows,valid=d['val_x'],d['val_valid']
    u,e=d['val_u'],d['val_event']
    tr=a.Surv.from_arrays(d['train_event'],d['train_u'])
    va=a.Surv.from_arrays(e&(u<=120),np.minimum(u,121.))
    net=b.model(202,10)
    scores=[]
    for arm in arms:
        for seed in SEEDS:
            net,offset=load(net,arm,seed)
            original=np.load(folder(arm,seed)/'val.npz')
            np.testing.assert_array_equal(original['id'],d['val_id'])
            for mode in ('full','mute_local','mute_global'):
                with intervention(net,mode):
                    S,r=predict(net,offset,rows,valid,local if arm in ('L','LA') else None)
                if mode=='full':
                    np.testing.assert_allclose(S,original['S'],rtol=1e-4,atol=1e-5)
                    np.testing.assert_array_equal(r,original['router'])
                    print('verified',arm,seed,'max error',abs(S-original['S']).max())
                scores.append(dict(arm=arm,seed=seed,mode=mode,C120=a.simple(1-S[:,-1],u,e),
                                   IBS=a.integrated_brier_score(tr,va,S,a.END),
                                   mean_risk=(1-S[:,-1]).mean(),
                                   risk_shift=np.abs(S[:,-1]-original['S'][:,-1]).mean(),
                                   routes_changed=(r!=original['router']).mean()))
    df=pd.DataFrame(scores)
    out=HERE/'reports'
    out.mkdir(exist_ok=True)
    df.to_csv(out/'interventions.csv',index=False)
    table=df.groupby(['arm','mode'],sort=False).mean().drop(columns='seed')
    table.to_csv(out/'intervention_means.csv')
    print(table.to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    run(p.parse_args().arms)
