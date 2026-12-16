"""Separate S1 (inspection age 100) comparator, without B10 rotation or averaging."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from sksurv.metrics import integrated_brier_score
from fit_r2 import fit, MODELS, HERE, SEEDS, b, summary
import score10 as s

PILOT = HERE.parents[2]/'scania_landmark_pilot/development.npz'
S1 = HERE.parents[1]/'solution'
OUT = HERE/'reports'


def prepare():
    rows = {}
    with np.load(PILOT) as f:
        for split, key in [('train', 'train0'), ('val', 'plan')]:
            d = {k: f[split+'_'+k] for k in ('id', 'u', 'event')}
            x, m = b.dual.b.base.cohort(f, split, 'TimesNet')[:2]
            m = m.bool()
            assert x.shape[1:] == (32, 204) and torch.isfinite(x).all()
            assert m.sum(1).min() >= 4 and len(set(d['id'])) == len(x)
            s0 = torch.cat([summary(a, v) for a, v in zip(x.split(512), m.split(512))])
            t = torch.as_tensor(d['u'], dtype=torch.float64, device='cuda')
            hit = torch.as_tensor(d['event'], device='cuda') & (t <= 120)
            rows[key] = dict(**d, age=np.full(len(x), 100.), x=x, m=m, s=s0, time=t, hit=hit)
    assert set(rows['train0']['id']).isdisjoint(rows['plan']['id'])
    assert len(rows['train0']['id']) == 16072 and len(rows['plan']['id']) == 3455
    return rows, x.new_zeros(204), x.new_ones(204), hashlib.sha256(PILOT.read_bytes()).hexdigest()


def report():
    with np.load(PILOT) as f:
        tr = s.a.Surv.from_arrays(f['train_event'], f['train_u'])
        d = {k: f['val_'+k] for k in ('id', 'u', 'event')}
    G = s.CensoringDistributionEstimator().fit(tr)
    u, e, end = d['u'], d['event'], s.a.END
    d['hits'] = s.a.event_mask(u, e)
    assert d['hits'].sum() == 186
    val = s.a.Surv.from_arrays(d['hits'], np.minimum(121, u))
    d['wc'] = (e[:, None] & (u[:, None] <= end))/G.predict_proba(np.minimum(u, 120))[:, None]
    d['ws'] = (u[:, None] > end)/G.predict_proba(end)
    old = pd.read_csv(S1/'matched/scores.csv').set_index(['arm', 'seed'])
    rows = []
    for arm in (*MODELS, 'TimesNet', 'on'):
        for seed in SEEDS[:3]:
            if arm in MODELS:
                folder = HERE/f'fixed/{arm}/run{seed}'
                source = folder/'plan.npz'
            else:
                folder = S1/f'run{seed}'/arm
                source = folder/('V2.npz' if arm == 'on' else 'TimesNet.npz')
            meta = json.loads((folder/'verified.json').read_text())
            with np.load(source) as p:
                np.testing.assert_array_equal(d['id'], p['id'])
                _, mu, S = s.a.areas(p['S'], end)
            ibs = s.a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2, end, axis=1)/108
            np.testing.assert_allclose(ibs.mean(), integrated_brier_score(tr, val, S, end),
                                       atol=1e-12, rtol=0)
            vals, _ = s.values(d, u > 0, (-mu, 1-S[:, -1], ibs))
            if arm in MODELS:
                assert meta['replay_max'] <= 1e-6 and meta['epoch'] == 1+np.argmax(meta['history'])
                np.testing.assert_allclose(vals[1], meta['best'], atol=1e-12, rtol=0)
            else:
                ref = old.loc[(arm, seed), s.COLS[1:]]
                np.testing.assert_allclose(vals[1:], ref, atol=1e-10, rtol=0)
            rows.append(dict(arm=arm, seed=seed, epoch=meta['epoch'], epochs=len(meta['history']),
                             replay_max=meta.get('replay_max'), **dict(zip(s.COLS, vals))))
    OUT.mkdir(exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT/'fixed.csv', index=False)
    print(scores.groupby('arm')[s.COLS].mean().round(7))


if __name__ == '__main__':
    data = prepare()
    for i in SEEDS[:3]:
        for name in MODELS:
            fit(name, i, *data, fixed=True)
    report()
