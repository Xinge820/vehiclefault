"""B9 optimizer with new paired seeds and opt-in encoder implementation."""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import random
import sys
import time
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'b9'
sys.path.insert(0,str(OLD))
from fit9 import Window, b, weights, restore, start8, matched8

FIRST = (42,1,2)
NEW = (3,4,5)
SEEDS = FIRST+NEW
CONTROLS = ('Dual9','Times9')
TRIAL = 'Coord'


def source(arm,seed):
    return OLD if arm in CONTROLS and seed in FIRST else HERE


def make(arm,tr,center,scale,initialize):
    if arm=='Times9':
        return matched8.make('TimesStart',tr,center,scale,initialize)
    net,info = start8.make('Start',tr,center,scale,initialize)
    if arm==TRIAL:
        from coord import install
        install(net.rformer)
    return net,info


def record(arm,seed):
    return b.dual.record(source(arm,seed)/'models'/arm/f'run{seed}')


def save(arm,seed,key,d,S,info):
    dest = HERE/'predictions'/arm/f'run{seed}'
    dest.mkdir(exist_ok=True,parents=True)
    path = dest/(key+'.npz')
    with np.load(OLD/'predictions/Dual9/run42'/path.name) as ref:
        for field in ('id','age'):
            np.testing.assert_array_equal(d[field],ref[field])
        if arm!='Times9':
            np.testing.assert_array_equal(info['teacher'],ref['teacher'])
    b.a.areas(S,b.EDGES)
    if path.exists():
        with np.load(path) as prev:
            np.testing.assert_allclose(prev['S'],S,rtol=0,atol=1e-6)
            for field,v in info.items():
                np.testing.assert_array_equal(prev[field],v)
    else:
        np.savez(path,id=d['id'],age=d['age'],S=S,**info)


def fit(arm,seed,rows,center,scale,weight,sha):
    root = HERE/'models'/arm/f'run{seed}'
    root.mkdir(parents=True,exist_ok=True)
    hist = root/'history.json'
    ref = record('Times9' if arm=='Times9' else 'Dual9',42)
    assert ref['sha']==sha and ref['regression_weight']==weight
    tr,va = rows['train0'],rows['plan']
    edges = torch.tensor(b.EDGES,dtype=torch.float32,device='cuda')
    offset = b.offset_for(tr,edges)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    gen = torch.Generator(device='cuda').manual_seed(seed)
    dual = arm!='Times9'
    net,init = make(arm,tr,center,scale,not hist.exists())
    if not hist.exists():
        if (root/'model.pt').exists():
            raise FileExistsError(root)
        win = Window(net)
        opt = torch.optim.AdamW(win.params,lr=.0001,weight_decay=.01)
        meta = dict(arm=arm,seed=seed,sha=sha,regression_weight=weight,init=init,orders=[],
                    history=[],params=sum(p.numel() for p in win.params),best=-1.,
                    initial=b.dual.b.digest(win.params))
        assert meta['params']==ref['params']
        for epoch in range(1,13):
            tic = time.monotonic()
            d = rows[b.TRAIN[(epoch-1)%4]]
            net.train()
            if dual:
                net.sem_encoder.backbone.eval()
            x,m = d['patch' if dual else 'dense']
            order = torch.randperm(len(x),device='cuda',generator=gen)
            meta['orders'].append(b.dual.b.digest([order]))
            for idx in order.split(128):
                opt.zero_grad(set_to_none=True)
                out,z = b.dual.b.base.forward(net,'V2' if dual else 'TimesNet',x[idx],m[idx],offset)
                parts = b.dual.b.horizon_loss(z,d['t'][idx],d['e'][idx],edges)
                loss = parts.objective(route=out.get('loss_route',0.),regression_weight=weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(win.params,1.,error_if_nonfinite=True)
                opt.step()
            with win.mean():
                S,info = b.evaluate(net,arm,tr,va,offset)
                value = float(b.a.simple(1-S[:,-1],va['u'],va['event']))
                meta['history'].append(value)
                if value>meta['best']:
                    meta.update(best=value,epoch=epoch)
                    torch.save(dict(arm=arm,seed=seed,sha=sha,epoch=epoch,offset=offset.cpu(),
                                    center=center.cpu(),scale=scale.cpu(),state=weights(net),
                                    periods=info.get('periods')),root/'model.pt')
                    np.savez(root/'plan.npz',S=S,id=va['id'],**info)
            print(arm,seed,epoch,round(value,6),round(time.monotonic()-tic,1),flush=True)
            if epoch>=6 and epoch-meta['epoch']>=3:
                break
        del opt,win,loss,out,parts,z
        hist.write_text(json.dumps(meta,indent=2))
    meta = json.loads(hist.read_text())
    ck = b.dual.checkpoint(root)
    assert meta['epoch']==ck['epoch']==1+np.argmax(meta['history'])
    assert ck['arm']==arm and ck['seed']==seed and ck['sha']==sha
    for k,v in [('center',center),('scale',scale),('offset',offset)]:
        torch.testing.assert_close(ck[k],v.cpu(),rtol=0,atol=0)
    restore(net,dual,ck)
    for key in b.KEYS:
        S,info = b.evaluate(net,arm,tr,rows[key],offset)
        if not dual:
            assert info['periods']==ck['periods']
        if key=='plan':
            with np.load(root/'plan.npz') as p:
                np.testing.assert_array_equal(va['id'],p['id'])
                np.testing.assert_allclose(S,p['S'],rtol=0,atol=1e-6)
                for k,v in info.items():
                    np.testing.assert_array_equal(p[k],v)
                meta['replay_max'] = float(np.max(abs(S-p['S'])))
        save(arm,seed,key,rows[key],S,info)
    (root/'verified.json').write_text(json.dumps(meta,indent=2))
    print('Verified',arm,seed,meta['epoch'],meta['replay_max'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=(*CONTROLS,TRIAL),default=CONTROLS)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=NEW)
    args = p.parse_args()
    data = b.prepare()
    with patch.object(b,'TIMES','Times9'):
        for seed in args.seeds:
            for arm in args.arms:
                if source(arm,seed)!=HERE:
                    raise ValueError('Original controls are already archived in B9.')
                fit(arm,seed,*data)
                torch.cuda.empty_cache()
