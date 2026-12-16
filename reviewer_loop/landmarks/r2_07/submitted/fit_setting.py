"""Train only on the archived Setting I training and selection rosters."""
import json
import math
import sys
import time
import numpy as np
import torch
from torch import nn
from data import HERE, CACHE, PRIVATE, SEEDS, GROUPS, digest

sys.path.insert(0, str(HERE.parents[1]/'b6'))
from survival_models import DeepSurv, DeepHit, DynamicDeepHit, summary, breslow, pmf_loss

MODELS = {'DeepSurv': DeepSurv, 'DeepHit': DeepHit, 'Dynamic-DeepHit': DynamicDeepHit}
DEVICE = 'cuda'


def load(key):
    with np.load(CACHE/f'{key}.npz') as p:
        d = {k:p[k] for k in p.files}
    _, n, hits = GROUPS[key]
    assert len(set(d['id'])) == n and d['event'].sum() == hits
    raw = np.load(CACHE/f'{key}.npy', mmap_mode='c')
    assert raw.shape == (n, 64, 204, 4)
    valid = raw[:, :, 0, :] != -99
    np.testing.assert_array_equal(valid.any(2), d['mask'])
    length = valid.reshape(n, 256).sum(1)
    assert length.min() >= 2
    np.testing.assert_array_equal(valid.reshape(n, 256), np.arange(256) >= 256-length[:, None])
    # Preserve every valid row, moving only the padding from the left to the right.
    width = int(length.max())
    x = torch.zeros((n, width, 204), device=DEVICE)
    m = torch.arange(width, device=DEVICE) < torch.tensor(length, device=DEVICE)[:, None]
    static = []
    for j in range(0, n, 512):
        sl = slice(j, j+512)
        a = torch.from_numpy(raw[sl]).to(DEVICE).transpose(2, 3).reshape(-1, 256, 204)
        idx = 256-torch.tensor(length[sl], device=DEVICE)[:, None]+torch.arange(width, device=DEVICE)
        x[sl] = a[torch.arange(len(a), device=DEVICE)[:, None], idx.clamp_max(255)].masked_fill(~m[sl, :, None], 0)
        static.append(summary(x[sl], m[sl]))
    assert torch.isfinite(x).all()
    return dict(**d, x=x, m=m, length=length, s=torch.cat(static),
                t=torch.tensor(d['time'], device=DEVICE), e=torch.tensor(d['event'], device=DEVICE).bool(),
                end=torch.as_tensor(d['edges'][1:], device=DEVICE, dtype=torch.float32))


def model(name):
    dynamic = name == 'Dynamic-DeepHit'
    net = MODELS[name](204 if dynamic else 817)
    if name != 'DeepSurv':
        net.cause[-1] = nn.Linear(64, 51)
    return net.to(DEVICE)


def prior(tr):
    t, e, end = tr['t'], tr['e'], tr['end']
    hit = (torch.searchsorted(end, t)[:, None] == torch.arange(50, device=t.device)) & e[:, None]
    known = (t[:, None] >= end) & ~hit
    h = (hit.sum(0)+.5)/(known.sum(0)+hit.sum(0)+1)
    S = torch.cat([h.new_ones(1), (1-h).cumprod(0)])
    return torch.cat([S[:-1]*h, S[-1:]]).log()


def logits(p):
    # Convert log masses (incl. tail) to conditional log odds at each endpoint.
    return (p[:, :-1]-p.double().flip(1).logcumsumexp(1).flip(1)[:, 1:]).float()


def decode(z, edges):
    h = z.float().sigmoid().clamp(1e-7, 1-1e-7)
    S = (1-h).cumprod(1)
    pmf = h*torch.cat([torch.ones_like(S[:, :1]), S[:, :-1]], 1)
    centers = torch.as_tensor((edges[1:]+edges[:-1])/2, device=z.device, dtype=h.dtype)
    A = ((pmf/(pmf.sum(1, keepdim=True)+1e-8))*centers).sum(1)
    B = (pmf*centers).sum(1)+S[:, -1]*float(edges[-1])
    return -A, S, B


def selection(z, d):
    # Same log-space B computation, subsample and strict pair comparison as run_scania_sur.
    h = z.sigmoid().clamp(1e-7, 1-1e-7)
    ls = torch.log(1-h).cumsum(1)
    p = (h.log()+torch.nn.functional.pad(ls[:, :-1], (1, 0))).exp()
    edges = d['edges']
    c = torch.tensor((edges[1:]+edges[:-1])/2, device=z.device).float()
    r = -((p*c).sum(1)+ls[:, -1].exp()*float(edges[-1])).cpu().numpy()
    idx = np.random.default_rng(42).choice(len(r), 3000, replace=False)
    risk, t, e = r[idx], d['time'][idx], d['event'][idx].astype(bool)
    delta = risk[e, None]-risk[None, :]
    pairs = t[e, None] < t[None, :]
    return float((((delta > 0)+.5*(delta == 0))*pairs).sum()/pairs.sum())


@torch.no_grad()
def predict(net, name, tr, d):
    net.eval()
    if name == 'DeepSurv':
        base = breslow(net(tr['s']), tr['t'], tr['e'], tr['end'])
        jumps = torch.diff(base, prepend=base.new_zeros(1))
        u = net(d['s']).double().exp()[:, None]*jumps.clamp_min(0)
        return (u+(-torch.expm1(-u)).clamp_min(1e-30).log()).float()
    x = d['x'] if name == 'Dynamic-DeepHit' else d['s']
    z = torch.cat([net(a, m)[0] for a, m in zip(x.split(128), d['m'].split(128))])
    return logits(z+prior(tr))


def risk_set(tr, order):
    idx = order[tr['t'][order].argsort(descending=True, stable=True)]
    t, e = tr['t'][idx], tr['e'][idx]
    pos = e.nonzero().flatten()
    ends = torch.searchsorted(-t, -t[pos], right=True)-1
    return tr['s'][idx], pos, ends


def partial(z, pos, ends):
    # Breslow denominators, sorted times with ties; vectorized in float64.
    v = z.double()-z.max().detach()
    return (v.exp().cumsum(0)[ends].log()-v[pos]).mean()


def fit(name, seed, tr, va):
    root = PRIVATE/name/f'run{seed}'
    root.mkdir(parents=True, exist_ok=True)
    ckpt = root/'best.pt'
    marker = root/'verified.json'
    torch.manual_seed(seed)
    net = model(name)
    gen = torch.Generator().manual_seed(seed)
    e = tr['event'].astype(bool)
    w = torch.tensor(np.where(e, 3/math.sqrt(e.sum()), 1/math.sqrt((~e).sum())), dtype=torch.double)
    offset = prior(tr)
    if not marker.exists():
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01, fused=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
        best, log = -1., []
        start = time.monotonic()
        for epoch in range(1, 101):
            net.train()
            ids = torch.multinomial(w, len(e), replacement=True, generator=gen)
            order = ids.cuda()
            if name == 'DeepSurv':
                x, pos, ends = risk_set(tr, order)
            lengths = tr['length'][ids.numpy()]
            for j, idx in enumerate(order.split(32)):
                opt.zero_grad(set_to_none=True)
                if name == 'DeepSurv':
                    loss = partial(net(x), pos, ends)
                else:
                    n = int(lengths[32*j:32*j+32].max())
                    x = tr['x'][idx, :n] if name == 'Dynamic-DeepHit' else tr['s'][idx]
                    z, aux = net(x, tr['m'][idx, :n])
                    nll, rank = pmf_loss(z+offset, tr['t'][idx], tr['e'][idx], tr['end'])
                    loss = nll+rank+.1*aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            scheduler.step()
            val = predict(net, name, tr, va)
            assert torch.isfinite(val).all()
            score = selection(val, va)
            log.append(dict(epoch=epoch, selection_C=score, order=digest(ids.numpy())))
            if score > best+1e-4:
                best, chosen = score, epoch
                torch.save(dict(model=name, seed=seed, state=net.state_dict(), selected=chosen,
                                edges=tr['end'].cpu(), val=val.cpu()), ckpt)
            print(name, seed, epoch, round(score, 6), chosen, round(time.monotonic()-start, 1), flush=True)
            if epoch-chosen >= 5:
                break
        (root/'history.json').write_text(json.dumps(log))
    log = json.loads((root/'history.json').read_text())
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert ck['seed'] == seed and ck['model'] == name
    torch.testing.assert_close(ck['edges'], tr['end'].cpu())
    net.load_state_dict(ck['state'])
    val = predict(net, name, tr, va)
    err = (val.cpu()-ck['val']).abs().max().item()
    assert err <= 1e-6 and selection(val, va) == log[ck['selected']-1]['selection_C']
    marker.write_text(json.dumps(dict(name=name, seed=seed, selected=ck['selected'], replay=err,
                                      params=sum(p.numel() for p in net.parameters()))))
    print('Verified', name, seed, ck['selected'], err, flush=True)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    tr, va = load('train'), load('selection')
    assert set(tr['id']).isdisjoint(va['id'])
    np.testing.assert_array_equal(tr['edges'], va['edges'])
    for seed in SEEDS:
        for name in MODELS:
            fit(name, seed, tr, va)
