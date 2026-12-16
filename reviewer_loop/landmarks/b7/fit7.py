"""Symmetric numeric preprocessing. Original B3 networks, route and objective terms."""
from data7 import HERE,BASE,block,TRAIN,KEYS,SEEDS,old,a
import argparse
import hashlib
import time
import random
import json
import numpy as np
import torch
import timesnet_b3 as ts
import rotate_center as dual

SGS = 'Dual7'
TIMES = 'TimesNet7'
D = 274
EDGES = a.END


def scale_stats(x,valid):
    rows = x[valid].copy()
    rows[:,2:99] = np.sqrt(rows[:,2:99])
    center = rows.mean(axis=0,dtype='d')
    scale = rows.std(axis=0,dtype='d').clip(.05)
    center[99:-16] = 0
    scale[99:-16] = 1
    return center.astype('f'),scale.astype('f')


def numeric(x,valid,center,scale):
    h = x.clone()
    h[...,2:99] = h[...,2:99].clamp_min(0).sqrt()
    h = ((h-center)/scale).clamp(-4,4)
    return h.masked_fill(~valid[...,None],0.)


def attach(net,center,scale):
    def transform(module,args):
        x = args[0].transpose(-1,-2)
        mask = x[...,0]>=0
        x = numeric(x,mask,center,scale).masked_fill(~mask[...,None],-99.)
        return (x.transpose(-1,-2).contiguous(),*args[1:])
    return net.rformer.register_forward_pre_hook(transform)


def prepare():
    sha = old.check()
    rows = {}
    for key in TRAIN+KEYS:
        d = block(key,True)
        with np.load(BASE/(key+'.npz')) as f:
            assert str(f['sha'])==sha
            np.testing.assert_array_equal(f['id'],d['id'])
            np.testing.assert_array_equal(f['age'],d['age'])
            extra = f['x']
            assert np.isfinite(extra).all() and not extra[~d['valid']].any()
        x = d.pop('x')
        x = np.concatenate([x[:,:,:-16],extra,x[:,:,-16:]],axis=-1)
        if key == 'train0':
            center,scale = [torch.tensor(v,device='cuda') for v in scale_stats(x,d['valid'])]
            rate = float(np.mean(d['event'] & (d['u']<=120)))
        mask = torch.as_tensor(d.pop('valid'),device='cuda')
        raw = torch.as_tensor(x,device='cuda')
        if key == 'train0':
            from scania import canonicalize
        patch,pm = canonicalize(raw,mask)
        dense = numeric(raw,mask,center,scale)
        rows[key] = dict(**d,patch=(patch,pm),dense=(dense,mask.long()),
                         t=torch.as_tensor(d['u'],dtype=torch.float32,device='cuda'),
                         e=torch.as_tensor(d['event'],device='cuda'))
    return rows,center,scale,.8*np.sqrt(rate).item(),sha


def offset_for(d,edges):
    u = d['t']
    hit = (torch.searchsorted(edges,u)[:,None] == torch.arange(10,device=u.device)) & d['e'][:,None]
    known = (u[:,None]>=edges)&~hit
    return ((hit.sum(0)+.5)/(known.sum(0)+.5)).log()


def make(name,train,center,scale,initialize):
    if name==TIMES:
        return ts.model(D),{}
    net = dual.b.model(D,10,train['patch'][0] if initialize else None)
    attach(net,center,scale)
    info = {}
    if initialize:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            info = dual.center(net.rformer,*train['patch'])
    return net,info


@torch.no_grad()
def evaluate(net,name,train,batch,offset):
    if name==TIMES:
        S,periods = ts.predict(net,train['dense'],batch['dense'],offset)
        return S,dict(periods=periods)
    S,r,t = dual.b.evaluate(net,batch['patch'],offset)
    return S,dict(router=r,teacher=t)


def save_result(name,seed,key,d,S,details):
    dest = HERE/'predictions'/name/f'run{seed}'
    dest.mkdir(exist_ok=True,parents=True)
    target = dest/(key+'.npz')
    with np.load(old.B5/'predictions/B3'/dest.name/target.name) as ref:
        for field in ('id','age'):
            np.testing.assert_array_equal(d[field],ref[field])
        if name==SGS:
            np.testing.assert_array_equal(details['teacher'],ref['teacher'])
    a.areas(S,EDGES)
    if target.exists():
        with np.load(target) as prev:
            for field,value in details.items():
                np.testing.assert_array_equal(value,prev[field])
            np.testing.assert_array_equal(prev['id'],d['id'])
            np.testing.assert_allclose(prev['S'],S,rtol=1e-6,atol=1e-6)
    else:
        np.savez(target,id=d['id'],age=d['age'],S=S,**details)


def run(name,seed,rows,center,scale,weight,sha):
    root = HERE/'models'/name/f'run{seed}'
    root.mkdir(exist_ok=True,parents=True)
    marker = root/'verified.json'
    train,va = rows['train0'],rows['plan']
    edges = torch.tensor(EDGES,dtype=torch.float32,device='cuda')
    offset = offset_for(train,edges)
    sgs = name==SGS
    ref = dual.folder('B3',seed) if sgs else old.B5/'TimesNet'/root.name
    original = dual.record(ref)
    assert original['data_sha256']==sha
    torch.testing.assert_close(offset.cpu(),dual.checkpoint(ref)['offset'],rtol=0,atol=0)
    if not (root/'history.json').exists():
        if (root/'model.pt').exists():
            raise FileExistsError(root)
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        gen = torch.Generator(device='cuda').manual_seed(seed)
        net,init = make(name,train,center,scale,True)
        par = [v for v in net.parameters() if v.requires_grad]
        opt = torch.optim.AdamW(par,lr=.0001,weight_decay=.01)
        meta = dict(seed=seed,arm=name,sha=sha,regression_weight=weight,init=init,
                    orders=[],history=[],params=sum(v.numel() for v in par))
        print('Begin',name,seed,weight,init,flush=True)
        best = -1
        for epoch in range(1,13):
            start = time.monotonic()
            d = rows[TRAIN[(epoch-1)%4]]
            net.train()
            if sgs:
                net.sem_encoder.backbone.eval()
            x,m = d['patch' if sgs else 'dense']
            order = torch.randperm(len(x),device='cuda',generator=gen)
            meta['orders'].append(dual.b.digest([order]))
            if epoch<=len(original['orders']):
                assert meta['orders'][-1]==original['orders'][epoch-1]
            for idx in order.split(128):
                opt.zero_grad(set_to_none=True)
                out,z = dual.b.base.forward(net,'V2' if sgs else 'TimesNet',x[idx],m[idx],offset)
                parts = dual.b.horizon_loss(z,d['t'][idx],d['e'][idx],edges)
                loss = parts.objective(route=out.get('loss_route',0.),regression_weight=weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(par,1.,error_if_nonfinite=True)
                opt.step()
            S,details = evaluate(net,name,train,va,offset)
            score = float(a.simple(1-S[:,-1],va['u'],va['event']))
            meta['history'].append(score)
            print(name,seed,epoch,round(score,6),round(time.monotonic()-start,1),flush=True)
            if score>best:
                best = score
                meta.update(best=best,epoch=epoch)
                state = {k:v.cpu() for k,v in net.state_dict().items() if not k.startswith('sem_encoder.backbone.')}
                torch.save(dict(seed=seed,arm=name,sha=sha,epoch=epoch,state=state,offset=offset.cpu(),
                                center=center.cpu(),scale=scale.cpu(),periods=details.get('periods')),root/'model.pt')
                np.savez(root/'plan.npz',id=va['id'],S=S,**details)
            if epoch>=6 and epoch-meta['epoch']>=3:
                break
        del par,opt,out,z,loss,parts
        (root/'history.json').write_text(json.dumps(meta,indent=2))
    else:
        net,_ = make(name,train,center,scale,False)
    meta = json.loads((root/'history.json').read_text())
    ck = dual.checkpoint(root)
    assert ck['arm']==name and ck['seed']==seed and ck['sha']==sha
    assert ck['epoch']==meta['epoch']==np.argmax(meta['history'])+1
    torch.testing.assert_close(ck['center'],center.cpu())
    torch.testing.assert_close(ck['scale'],scale.cpu())
    if sgs:
        dual.load(net,ck)
    else:
        net.load_state_dict(ck['state'])
    net.eval()
    for key in KEYS:
        d = rows[key]
        S,details = evaluate(net,name,train,d,ck['offset'].cuda())
        if not sgs:
            assert details['periods']==ck['periods']
        if key=='plan':
            with np.load(root/'plan.npz') as f:
                np.testing.assert_array_equal(f['id'],d['id'])
                for k,v in details.items():
                    np.testing.assert_array_equal(f[k],v)
                np.testing.assert_allclose(f['S'],S,rtol=1.e-6,atol=1.e-6)
                meta['replay_max'] = float(abs(f['S']-S).max())
        save_result(name,seed,key,d,S,details)
    marker.write_text(json.dumps(meta,indent=2))
    print('Verified',name,seed,meta['epoch'],meta['replay_max'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',choices=[SGS,TIMES],default=[SGS,TIMES])
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args = parser.parse_args()
    inputs = prepare()
    for seed in args.seeds:
        for name in args.arms:
            run(name,seed,*inputs)
            torch.cuda.empty_cache()
