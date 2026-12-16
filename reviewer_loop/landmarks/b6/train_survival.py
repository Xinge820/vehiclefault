"""Fit and replay three B6 survival comparators, without accessing independent test cars."""
import argparse
import json
import hashlib
import numpy as np
import torch
from data_b6 import HERE, B5, TRAIN, KEYS, SEEDS, a, check, block, save
from survival_models import (DeepSurv, DeepHit, DynamicDeepHit, summary, cox_loss,
                             breslow, pmf_loss, pmf_survival)

MODELS = {'DeepSurv':DeepSurv,'DeepHit':DeepHit,'Dynamic-DeepHit':DynamicDeepHit}


def prepare(device):
    data = {}
    for key in TRAIN+KEYS:
        d = block(key,True)
        x = torch.as_tensor(d.pop('x'),device=device)
        m = torch.as_tensor(d.pop('valid'),device=device)
        s = torch.cat([summary(i,j) for i,j in zip(x.split(512),m.split(512))])
        if key == 'train0':
            sd, mu = torch.std_mean(x[m],dim=0,correction=0)
            xs = (mu,sd.clamp_min(1.e-5))
            std, mean = torch.std_mean(s,dim=0,correction=0)
            ss = (mean,std.clamp_min(.001))
        s = ((s-ss[0])/ss[1]).clamp(-5,5)
        x = ((x-xs[0])/xs[1]).clamp(-5,5).masked_fill(~m[:,:,None],0)
        time = torch.as_tensor(d['u'],dtype=torch.float64,device=device)
        hit = torch.as_tensor(d['event'],device=device) & (time<=120)
        data[key] = dict(**d,x=x,m=m,s=s,time=time,hit=hit)
    return data, dict(x=xs,s=ss)


def log_prior(train,edges):
    event, t = train['hit'], train['time']
    hits = (torch.searchsorted(edges,t)[:,None]==torch.arange(10,device=t.device)) & event[:,None]
    done = (t[:,None]>=edges) & ~hits
    h = (hits.sum(0)+.5)/(hits.sum(0)+done.sum(0)+1)
    s = torch.cat([h.new_ones(1), (1-h).cumprod(0)])
    return torch.cat([s[:-1]*h,s[-1:]]).log()


@torch.no_grad()
def curves(net,d,offset,cox,dynamic):
    net.eval()
    if cox:
        S = torch.exp(-net(d['s']).double().exp()[:,None]*offset)
    else:
        inp = d['x'] if dynamic else d['s']
        scores = [net(x,m)[0] for x,m in zip(inp.split(256),d['m'].split(256))]
        S = pmf_survival(torch.cat(scores)+offset)
    return S.cpu().numpy()


def train(name,seed,data,scalers,sha,device):
    path = HERE/'models'/name/f'run{seed}'
    marker = path/'verified.json'
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cox, dynamic = name=='DeepSurv',name=='Dynamic-DeepHit'
    edges = torch.as_tensor(a.END,device=device)
    width = data['train0']['x' if dynamic else 's'].shape[-1]
    make = lambda: MODELS[name](width).to(device)
    va = data['plan']
    if not marker.exists():
        if (path/'model.pt').exists():
            raise FileExistsError('Incomplete training in '+str(path))
        net = make()
        opt = torch.optim.AdamW(net.parameters(),lr=1.e-3 if cox else .0005,weight_decay=.001)
        generator = torch.Generator(device=device).manual_seed(seed)
        ref = json.loads((B5/'TimesNet'/f'run{seed}/verified.json').read_text())
        prior = log_prior(data['train0'],edges)
        history = []
        best = -1
        for epoch in range(1,13):
            d = data[TRAIN[(epoch-1)%4]]
            net.train()
            if cox:
                # Full calendar risk sets. Multiple full-batch gradient steps per epoch.
                for _ in range(8):
                    opt.zero_grad(set_to_none=True)
                    z = net(d['s'])
                    loss = cox_loss(z,d['time'].clamp_max(120),d['hit'])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    tr = data['train0']
                    offset = breslow(net(tr['s']),tr['time'].clamp_max(120),tr['hit'],edges)
            else:
                order = torch.randperm(len(d['id']),device=device,generator=generator)
                if device == 'cuda' and epoch <= len(ref['orders']):
                    assert hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest() == ref['orders'][epoch-1]
                for idx in order.split(128):
                    opt.zero_grad(set_to_none=True)
                    z, aux = net(d['x' if dynamic else 's'][idx],d['m'][idx])
                    nll,rank = pmf_loss(z+prior,d['time'][idx],d['hit'][idx],edges)
                    loss = nll+rank+.1*aux
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                offset = prior
            S = curves(net,va,offset,cox,dynamic)
            c = float(a.simple(1-S[:,-1],va['u'],va['event']))
            history.append(c)
            if c>best:
                best, selected = c,epoch
                torch.save(dict(model=name,width=width,seed=seed,epoch=epoch,state=net.state_dict(),
                                scalers=scalers,offset=offset,sha=sha),path/'model.pt')
                np.savez(path/'val.npz',id=va['id'],age=va['age'],S=S)
            if epoch>=6 and epoch-selected>=3:
                break
        meta = dict(seed=seed,model=name,epoch=selected,best=best,history=history,sha=sha,
                    parameters=sum(p.numel() for p in net.parameters()))
        (path/'history.json').write_text(json.dumps(meta,indent=2))
    meta = json.loads((path/'history.json').read_text())
    ck = torch.load(path/'model.pt',map_location=device,weights_only=True)
    assert ck['sha'] == meta['sha'] == sha and ck['seed'] == seed and ck['model'] == name
    assert ck['epoch'] == meta['epoch'] == np.argmax(meta['history'])+1
    for key in scalers:
        torch.testing.assert_close(ck['scalers'][key],scalers[key])
    restored = make()
    restored.load_state_dict(ck['state'])
    for key in KEYS:
        d = data[key]
        S = curves(restored,d,ck['offset'],cox,dynamic)
        if key == 'plan':
            with np.load(path/'val.npz') as f:
                np.testing.assert_array_equal(f['id'],d['id'])
                np.testing.assert_array_equal(f['age'],d['age'])
                np.testing.assert_allclose(S,f['S'],rtol=1e-6,atol=1e-6)
                meta['replay_max'] = float(abs(S-f['S']).max())
        save(name,seed,key,d,S)
    marker.write_text(json.dumps(meta,indent=2))
    print('Verified',name,seed,meta['epoch'],meta['best'],meta['replay_max'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--models',choices=tuple(MODELS),nargs='+',default=list(MODELS))
    args = p.parse_args()
    sha = check()
    data,scalers = prepare(args.device)
    for name in args.models:
        for seed in SEEDS:
            train(name,seed,data,scalers,sha,args.device)
