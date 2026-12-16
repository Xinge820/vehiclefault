"""R2-07. Use B10's six seeds, dense inputs, optimizer and model selection."""
from pathlib import Path
from contextlib import nullcontext
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'b10'))
from fit10 import b, Window, SEEDS, source, record
from train_survival import MODELS, curves, log_prior
from survival_models import breslow, cox_loss, pmf_loss, summary


def prepare():
    rows, center, scale, _, sha = b.prepare()
    for d in rows.values():
        del d['patch']
        x, mask = d.pop('dense')
        m = mask.bool()
        assert x.shape[1:] == (32, 274) and m.sum(1).min() >= 4
        s = torch.cat([summary(a, v) for a, v in zip(x.split(512), m.split(512))])
        t = torch.as_tensor(d['u'], dtype=torch.float64, device=x.device)
        d.update(x=x, m=m, s=s, time=t, hit=d['e'] & (t <= 120))
    torch.cuda.empty_cache()
    return rows, center, scale, sha


def fit(name, seed, rows, center, scale, sha, *, fixed=False):
    path = HERE/('fixed' if fixed else 'models')/name/f'run{seed}'
    path.mkdir(parents=True, exist_ok=True)
    ckpt = path/'best.pt'
    if fixed:
        other = HERE.parents[1]/f'solution/run{seed}/TimesNet'
        ref = json.loads((other/'verified.json').read_text())
        assert ref['time_scale'] == 'horizon' and ref['seed'] == seed
    else:
        ref = record('Times9', seed)
        assert ref['sha'] == sha and ref['seed'] == seed
    cox, dynamic = name == 'DeepSurv', name == 'Dynamic-DeepHit'
    field = 'x' if dynamic else 's'
    tr, va = rows['train0'], rows['plan']
    width = tr[field].size(-1)
    edges = torch.as_tensor(b.EDGES, device='cuda', dtype=torch.float64)
    prior = log_prior(tr, edges)
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device='cuda').manual_seed(seed)
    net = MODELS[name](width).cuda()
    if not (path/'history.json').exists():
        win = Window(net)
        opt = torch.optim.AdamW(win.params, lr=1e-4, weight_decay=.001 if fixed else .01)
        meta = dict(arm=name, seed=seed, sha=sha, width=width, orders=[], history=[],
                    params=sum(p.numel() for p in win.params), best=-1., steps=0)
        for epoch in range(1, 13):
            d = tr if fixed else rows[b.TRAIN[(epoch-1) % 4]]
            net.train()
            order = torch.randperm(len(d['id']), device='cuda', generator=gen)
            if not cox:
                digest = b.dual.b.digest([order])
                if epoch <= len(ref['orders']):
                    assert digest == ref['orders'][epoch-1]
                meta['orders'].append(digest)
            # Each Cox step uses all risk sets, with the same step count as TimesNet.
            for idx in order.split(128):
                opt.zero_grad(set_to_none=True)
                if cox:
                    loss = cox_loss(net(d['s']), d['time'].clamp_max(120), d['hit'])
                else:
                    z, aux = net(d[field][idx], d['m'][idx])
                    nll, rank = pmf_loss(z+prior, d['time'][idx], d['hit'][idx], edges)
                    loss = nll + rank + .1*aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(win.params, 1., error_if_nonfinite=True)
                opt.step()
                meta['steps'] += 1
            with (nullcontext() if fixed else win.mean()), torch.no_grad():
                net.eval()
                offset = (breslow(net(tr['s']), tr['time'].clamp_max(120), tr['hit'], edges)
                          if cox else prior)
                S = curves(net, va, offset, cox, dynamic)
                value = float(b.a.simple(1-S[:, -1], va['u'], va['event']))
                meta['history'].append(value)
                if value > meta['best']:
                    meta.update(epoch=epoch, best=value)
                    torch.save(dict(arm=name, seed=seed, epoch=epoch, sha=sha, width=width,
                                    state=net.state_dict(), offset=offset, center=center,
                                    scale=scale), ckpt)
                    np.savez(path/'selected.npz', S=S, id=va['id'], age=va['age'])
            if epoch >= 6 and epoch-meta['epoch'] >= 3:
                break
        (path/'history.json').write_text(json.dumps(meta, indent=2))

    meta = json.loads((path/'history.json').read_text())
    ck = torch.load(ckpt, map_location='cuda', weights_only=True)
    assert ck['epoch'] == meta['epoch'] == 1+np.argmax(meta['history'])
    for key, value in dict(arm=name, seed=seed, sha=sha, width=width).items():
        assert ck[key] == meta[key] == value
    for key, value in dict(center=center, scale=scale).items():
        torch.testing.assert_close(ck[key], value, atol=0, rtol=0)
    net = MODELS[name](width).cuda()
    net.load_state_dict(ck['state'])
    net.eval()
    with torch.no_grad():
        offset = (breslow(net(tr['s']), tr['time'].clamp_max(120), tr['hit'], edges)
                  if cox else prior)
        torch.testing.assert_close(ck['offset'], offset)
    meta['replay_max'] = 0.
    for key in (('plan',) if fixed else b.KEYS):
        d = rows[key]
        S = curves(net, d, ck['offset'], cox, dynamic)
        b.a.areas(S, b.EDGES)
        file = path/(key+'.npz')
        ref_file = (other/'TimesNet.npz' if fixed else
                    source('Times9', seed)/'predictions/Times9'/path.name/file.name)
        with np.load(ref_file) as ref_out:
            for k in (('id',) if fixed else ('id', 'age')):
                np.testing.assert_array_equal(d[k], ref_out[k])
        for prev in ([path/'selected.npz'] if key == 'plan' else []) + ([file] if file.exists() else []):
            with np.load(prev) as p:
                for k in ('id', 'age'):
                    np.testing.assert_array_equal(d[k], p[k])
                np.testing.assert_allclose(S, p['S'], rtol=0, atol=1e-6)
                meta['replay_max'] = max(meta['replay_max'], float(abs(S-p['S']).max()))
        if not file.exists():
            np.savez(file, S=S, id=d['id'], age=d['age'])
    (path/'verified.json').write_text(json.dumps(meta, indent=2))
    print('Verified', name, seed, meta['epoch'], len(meta['history']), meta['replay_max'], flush=True)


def main():
    data = prepare()
    print('Prepared', data[-1], flush=True)
    for seed in SEEDS:
        for name in MODELS:
            fit(name, seed, *data)


if __name__ == '__main__':
    main()
