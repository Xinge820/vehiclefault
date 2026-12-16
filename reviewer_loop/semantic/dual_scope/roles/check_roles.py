"""Reconstruct unlabelled validation inputs, then verify each archived prediction."""
from train_roles import HERE,DATA,b,SEEDS,setup
from analyze_roles import folder
from scania import canonicalize
import numpy as np
import torch
import pandas as pd


@torch.no_grad()
def predict(net,condition,offset,x,m,seed):
    curves=[];routes=[]
    with setup(net,condition,seed):
        net.eval()
        for start in range(0,len(x),b.base.BATCH):
            sl=slice(start,start+b.base.BATCH)
            features,mask=canonicalize(torch.as_tensor(x[sl],device='cuda'),torch.as_tensor(m[sl],device='cuda'))
            out,z=b.base.forward(net,'V2',features,mask,offset)
            curves.append(torch.nn.functional.logsigmoid(-z.double()).cumsum(1).exp().cpu())
            routes.append(out['top1'].cpu())
    return torch.cat(curves).numpy(),torch.cat(routes).numpy()


def verify():
    d=np.load(DATA)
    x,m=d['val_x'],d['val_valid']
    net=b.model(202,10)
    results=[]
    for arm in ('Base','G','L','Mask'):
        for seed in SEEDS:
            path=folder(arm,seed)
            assert (path/'verified.json').exists()
            ck=torch.load(path/'model.pt',map_location='cpu',weights_only=True)
            missing,unexpected=net.load_state_dict(ck['state'],strict=False)
            assert not unexpected and all(k.startswith('sem_encoder.backbone.') for k in missing)
            # Mask is a training-only regularizer. Its deployed model runs without hooks.
            S,r=predict(net,arm if arm in ('G','L') else 'Base',ck['offset'].cuda(),x,m,seed)
            ref=np.load(path/'val.npz')
            np.testing.assert_array_equal(ref['id'],d['val_id'])
            np.testing.assert_array_equal(ref['router'],r)
            np.testing.assert_allclose(S,ref['S'],atol=1e-5,rtol=1e-4)
            err=abs(ref['S']-S).max()
            print(arm,seed,'max S diff',err,flush=True)
            results.append(dict(arm=arm,seed=seed,max_survival_diff=err,route_mismatches=int((ref['router']!=r).sum())))
    (HERE/'reports').mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(HERE/'reports/replay.csv',index=False)

if __name__=='__main__': verify()
