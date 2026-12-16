"""One optimized network, evaluated with a rolling four-epoch parameter mean."""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import argparse
import sys
import json
import random
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'b8'
sys.path.insert(0,str(PREV))
import start8
import matched8
from fit8 import b

BASE={'Dual9':'Start','Times9':'TimesStart'}


class Window:
    def __init__(self,model):
        self.params=[p for p in model.parameters() if p.requires_grad]
        self.states=deque(maxlen=4)

    @contextmanager
    def mean(self):
        state=[p.detach().clone() for p in self.params]
        self.states.append(state)
        try:
            with torch.no_grad():
                for p,views in zip(self.params,zip(*self.states)):
                    p.copy_(torch.stack(views).mean(0))
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.params,state)


def weights(net):
    return {k:v.detach().cpu() for k,v in net.state_dict().items()
            if not k.startswith('sem_encoder.backbone.')}


def restore(net,sgs,ck):
    if sgs:
        b.dual.load(net,ck)
    else:
        net.load_state_dict(ck['state'])
    net.eval()


def train(arm,seed,rows,center,scale,weight,sha):
    root=HERE/'models'/arm/f'run{seed}'
    path=root/'history.json'
    root.mkdir(exist_ok=True,parents=True)
    ref=b.dual.record(PREV/'models'/BASE[arm]/root.name)
    assert ref['sha']==sha and ref['regression_weight']==weight and ref['seed']==seed
    tr,va=rows['train0'],rows['plan']
    edges=torch.tensor(b.EDGES,dtype=torch.float32,device='cuda')
    offset=b.offset_for(tr,edges)
    sgs=arm=='Dual9'
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    make=start8.make if sgs else matched8.make
    net,init=make(BASE[arm],tr,center,scale,not path.exists())
    def evaluate(batch):
        return b.evaluate(net,arm,tr,batch,offset)
    def score(S):
        return float(b.a.simple(1-S[:,-1],va['u'],va['event']))
    if not path.exists():
        if (root/'model.pt').exists():
            raise FileExistsError('Incomplete run, preserve and inspect '+str(root))
        win=Window(net)
        opt=torch.optim.AdamW(win.params,lr=.0001,weight_decay=.01)
        meta=dict(arm=arm,seed=seed,sha=sha,regression_weight=weight,init=init,orders=[],
                  history=[],instant=[],params=sum(p.numel() for p in win.params),best=-1.)
        assert meta['params']==ref['params']
        for epoch in range(1,13):
            tic=time.monotonic()
            d=rows[b.TRAIN[(epoch-1)%4]]
            net.train()
            if sgs:
                net.sem_encoder.backbone.eval()
            x,m=d['patch' if sgs else 'dense']
            order=torch.randperm(len(x),device='cuda',generator=gen)
            meta['orders'].append(b.dual.b.digest([order]))
            if epoch<=len(ref['orders']):
                assert meta['orders'][-1]==ref['orders'][epoch-1]
            for idx in order.split(128):
                opt.zero_grad(set_to_none=True)
                out,z=b.dual.b.base.forward(net,'V2' if sgs else 'TimesNet',x[idx],m[idx],offset)
                parts=b.dual.b.horizon_loss(z,d['t'][idx],d['e'][idx],edges)
                loss=parts.objective(route=out.get('loss_route',0.),regression_weight=weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(win.params,1.,error_if_nonfinite=True)
                opt.step()
            # Preserve RNG streams even if baseline evaluation uses sampling.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                raw,details=evaluate(va)
            meta['instant'].append(score(raw))
            with win.mean():
                S,info=evaluate(va)
                value=score(S)
                meta['history'].append(value)
                improved=value>meta['best']
                if improved:
                    meta.update(best=value,epoch=epoch)
                    common=dict(arm=arm,seed=seed,sha=sha,epoch=epoch,offset=offset.cpu(),
                                center=center.cpu(),scale=scale.cpu())
                    torch.save(dict(**common,state=weights(net),periods=info.get('periods')),root/'model.pt')
                    np.savez(root/'plan.npz',S=S,id=va['id'],**info)
            if improved:
                torch.save(dict(**common,state=weights(net),periods=details.get('periods')),root/'instant.pt')
                np.savez(root/'instant.npz',S=raw,id=va['id'],**details)
            print(arm,seed,epoch,round(value,6),round(meta['instant'][-1],6),
                  round(time.monotonic()-tic,1),flush=True)
            if epoch>=6 and epoch-meta['epoch']>=3:
                break
        del opt,win,loss,out,parts,z
        path.write_text(json.dumps(meta,indent=2))
    meta=json.loads(path.read_text())
    n=min(len(meta['instant']),len(ref['history']))
    meta['shared_epochs']=n
    meta['max_trajectory_delta']=float(np.max(np.abs(np.subtract(meta['instant'][:n],ref['history'][:n]))))
    assert meta['epoch']==1+np.argmax(meta['history'])
    for suffix,file,forecast in [('','model.pt','plan.npz'),('Raw','instant.pt','instant.npz')]:
        ck=torch.load(root/file,map_location='cpu',weights_only=True)
        assert ck['arm']==arm and ck['seed']==seed and ck['sha']==sha and ck['epoch']==meta['epoch']
        for key,value in [('center',center),('scale',scale),('offset',offset)]:
            torch.testing.assert_close(ck[key],value.cpu(),rtol=0,atol=0)
        restore(net,sgs,ck)
        for key in b.KEYS:
            S,info=evaluate(rows[key])
            if not sgs:
                assert ck['periods']==info['periods']
            if key=='plan':
                with np.load(root/forecast) as f:
                    np.testing.assert_array_equal(f['id'],va['id'])
                    np.testing.assert_allclose(S,f['S'],rtol=0,atol=1e-6)
                    for field,value in info.items():
                        np.testing.assert_array_equal(f[field],value)
                    meta['replay_max'+suffix]=float(np.max(np.abs(S-f['S'])))
            with patch.object(b,'SGS','Dual9'+suffix):
                b.save_result(arm+suffix,seed,key,rows[key],S,info)
    (root/'verified.json').write_text(json.dumps(meta,indent=2))
    print('Verified',arm,seed,meta['epoch'],meta['replay_max'],meta['max_trajectory_delta'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=BASE,default=list(BASE))
    p.add_argument('--seeds',nargs='+',choices=b.SEEDS,type=int,default=b.SEEDS)
    args=p.parse_args()
    datasets=b.prepare()
    with patch.multiple(b,HERE=HERE,SGS='Dual9',TIMES='Times9'):
        for seed in args.seeds:
            for arm in args.arms:
                train(arm,seed,*datasets)
                torch.cuda.empty_cache()
