"""Observe the frozen post-expert sequence, and pool TimesNet's saved sequence the same way."""
from unittest.mock import patch
import json
import numpy as np
import torch
from data_b6 import HERE, B5, check, SEEDS, TRAIN, KEYS, save, block
from fit_heads import fit, logits, predict


def pool(x,m):
    n = m.sum(1,keepdim=True)
    assert torch.all(n>0)
    mu = (x*m[:,:,None]).sum(1)/n
    sd = (((x-mu[:,None]).square()*m[:,:,None]).sum(1)/n).sqrt()
    idx = (torch.arange(x.size(1),device=x.device)[None,:]*m).amax(1)
    last = x[torch.arange(len(x),device=x.device),idx]
    return torch.cat([last,mu,sd,last-mu],1)


@torch.no_grad()
def extract(sha):
    import rotate_center as dual
    d,tr,_,cal,digest = dual.cohorts()
    assert digest==sha
    batches = {key:cal[i][0] for i,key in enumerate(TRAIN)}
    for key in KEYS:
        if key == 'plan':
            raw = d
        else:
            with np.load(HERE.parent/'b4'/(key+'.npz')) as f:
                raw = dict(f)
        batches[key] = dual.b.base.cohort(raw,'val','V2')
    net = dual.b.model(202,10)
    for seed in SEEDS:
        source = HERE/'cache/Combined'/f'run{seed}'
        dest = HERE/'pool'/f'run{seed}'
        dest.mkdir(exist_ok=True,parents=True)
        ck = dual.checkpoint(dual.folder('Combined',seed))
        dual.load(net,ck)
        assert ck['seed']==seed
        forward = net.moe.forward_routed
        captured = []
        def tap(x,p):
            y = forward(x,p)
            captured.append(y.float().reshape(-1,8,y.size(-1)))
            return y
        errors = {}
        with patch.object(net.moe,'forward_routed',tap):
            for key,batch in batches.items():
                representations = []
                curves = []
                for x,m in zip(batch[0].split(128),batch[1].split(128)):
                    out,z = dual.b.base.forward(net,'V2',x,m,ck['offset'].cuda())
                    sequence = captured.pop()
                    pooled = (sequence*out['pool_weights'].unsqueeze(-1)).sum(1)
                    assert torch.isfinite(pooled).all()
                    representations.append(pool(sequence,m.bool()).cpu())
                    curves.append(torch.nn.functional.logsigmoid(-z.double()).cumsum(1).exp().cpu())
                S = torch.cat(curves).numpy()
                with np.load(source/(key+'.npz')) as f:
                    np.testing.assert_allclose(S,f['S'],atol=1.e-6,rtol=1.e-6)
                    errors[key] = float(abs(S-f['S']).max())
                    np.savez(dest/(key+'.npz'),id=f['id'],x=torch.cat(representations).numpy())
        (dest/'verified.json').write_text(json.dumps(dict(sha=sha,errors=errors)))
        print('Sequence replay',seed,max(errors.values()),flush=True)


def run(arm,seed,sha):
    root = HERE/'cache'/arm/f'run{seed}'
    parent = json.loads((root/'verified.json').read_text())
    assert parent['sha']==sha
    def load(key):
        d = block(key)
        with np.load(root/(key+'.npz')) as cache:
            np.testing.assert_array_equal(cache['id'],d['id'])
            S = cache['S']
            if arm=='TimesNet':
                file = HERE.parent/'b2/data/development.npz'
                if key in TRAIN[1:]:
                    file = HERE.parent/'b3/calendar'/f'fold{key[-1]}.npz'
                elif key in KEYS[1:]:
                    file = HERE.parent/'b4'/(key+'.npz')
                with np.load(file) as f:
                    mask = torch.from_numpy(f['train_valid' if key in TRAIN else 'val_valid'])
                seq = torch.from_numpy(cache['x']).reshape(len(S),32,64)
                x = pool(seq,mask).numpy()
            else:
                saved = HERE/'pool'/root.name
                assert json.loads((saved/'verified.json').read_text())['sha']==sha
                with np.load(saved/(key+'.npz')) as values:
                    np.testing.assert_array_equal(values['id'],d['id'])
                    x = values['x']
        return d,x,logits(S)
    tr = [load(k) for k in TRAIN]
    x = np.vstack([b[1] for b in tr])
    z = np.vstack([b[2] for b in tr])
    u,e = [np.concatenate([b[0][key] for b in tr]) for key in ('u','event')]
    mu = x.mean(0,dtype='d').astype('f')
    sd = x.std(0,dtype='d').clip(.0001).astype('f')
    label = arm+'Pool'
    out = HERE/'models'/label/root.name
    out.mkdir(exist_ok=True,parents=True)
    if not (out/'head.npz').exists():
        params = fit(z,((x-mu)/sd).clip(-5,5),u,e,True)
        np.savez(out/'head.npz',mu=mu,sd=sd,sha=sha,**params)
    with np.load(out/'head.npz') as f:
        pars = dict(f)
    assert str(pars['sha'])==sha
    for key in KEYS:
        d,x,z = load(key)
        s = predict(z,((x-pars['mu'])/pars['sd']).clip(-5,5),pars)
        save(label,seed,key,d,s)
    info = dict(seed=seed,epoch=parent['epoch'],sha=sha,slope=float(pars['slope']),width=len(mu))
    (out/'verified.json').write_text(json.dumps(info))
    print('Verified',label,seed,flush=True)


if __name__ == '__main__':
    sha = check()
    extract(sha)
    for arm in ('TimesNet','Combined'):
        for seed in SEEDS:
            run(arm,seed,sha)
