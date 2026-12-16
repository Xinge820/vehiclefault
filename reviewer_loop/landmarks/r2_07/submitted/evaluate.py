"""After *all* nine selections, apply the archived test readout and scorer."""
import json
import numpy as np
import pandas as pd
import sys
import torch
from fit_setting import HERE, SEEDS, MODELS, PRIVATE, load, model, predict, decode, selection
from data import ARCH, digest

OUT = HERE/'reports'
REF = HERE.parents[2]/'semantic/appendix_g/private'
KEYS = ['C-index', 'IBS', 'TD-AUC', 'RMSE_B', 'MAE_B', 'C_B', 'C_A']


def verify_runs():
    histories = []
    for name in MODELS:
        for seed in SEEDS:
            root = PRIVATE/name/f'run{seed}'
            rec = json.loads((root/'verified.json').read_text())
            assert rec['seed'] == seed and rec['name'] == name and rec['replay'] <= 1e-6
            log = json.loads((root/'history.json').read_text())
            best = -1.
            for epoch, row in enumerate(log, 1):
                assert epoch == row['epoch']
                if row['selection_C'] > best+1e-4:
                    best, chosen = row['selection_C'], epoch
                assert (epoch-chosen >= 5 or epoch == 100) == (epoch == len(log))
                histories.append(dict(**rec, **row))
            assert rec['selected'] == chosen
    hist = pd.DataFrame(histories)
    assert hist.groupby(['seed', 'epoch']).order.nunique().max() == 1
    return hist


def infer():
    hist = verify_runs()
    torch.backends.cuda.matmul.allow_tf32 = True
    tr, va = load('train'), load('selection')
    test = load('test')
    assert set(test['id']).isdisjoint(set(tr['id']) | set(va['id']))
    np.testing.assert_array_equal(test['edges'], tr['edges'])
    for name in MODELS:
        for seed in SEEDS:
            path = PRIVATE/name/f'run{seed}'
            ck = torch.load(path/'best.pt', map_location='cpu', weights_only=True)
            net = model(name)
            net.load_state_dict(ck['state'])
            assert ck['model'] == name and ck['seed'] == seed
            val = predict(net, name, tr, va)
            torch.testing.assert_close(val.cpu(), ck['val'], rtol=0, atol=1e-6)
            row = hist[(hist.name == name) & (hist.seed == seed) & (hist.epoch == hist.selected)].iloc[0]
            assert ck['selected'] == row.selected and selection(val, va) == row.selection_C
            z = predict(net, name, tr, test)
            assert torch.isfinite(z).all()
            r, S, B = [x.cpu().numpy() for x in decode(z, test['edges'])]
            payload = {k:test[k] for k in ['id', 'event', 'time', 'edges', 'last']}
            np.savez(path/'test.npz', **payload, risk=r, S=S, rul=np.maximum(B-test['last'], 0))
            print('Replayed and predicted', name, seed, flush=True)
    OUT.mkdir(exist_ok=True)
    hist.to_csv(OUT/'selection.csv', index=False)


def score():
    sys.path.insert(0, str(ARCH))
    import eval4downstream as ev
    ref = None
    scores, risks, archived = [], {}, {}
    for name in [*MODELS, 'SGS', 'TimesNet']:
        risks[name] = []
        archived[name] = []
        for seed in SEEDS:
            path = (PRIVATE/name/f'run{seed}/test.npz' if name in MODELS else REF/f'{name}_{seed}.npz')
            with np.load(path) as p:
                d = dict(p)
            if ref is None:
                ref = d
            for k in ['id', 'event', 'time', 'edges', 'last']:
                np.testing.assert_array_equal(d[k], ref[k])
            t, e, last, edges, S, r = (d[k] for k in ['time', 'event', 'last', 'edges', 'S', 'risk'])
            assert len(set(d['id'])) == 3533 and e.sum() == 341 and S.shape == (3533, 50)
            assert np.isfinite(S).all() and (np.diff(S, axis=1) <= 0).all() and 0 <= S.min() <= S.max() <= 1
            grid = np.linspace(edges[-1]/20, edges[-1]*.9, 20)
            diff = (d['rul']-np.maximum(t-last, 0))[e == 1]
            # Archived risk is -A. Use the unshifted, tail-inclusive -B for the primary ranking.
            mass = -np.diff(S.astype(float), axis=1, prepend=np.ones((len(t), 1)))
            B = mass@((edges[:-1]+edges[1:])/2)+S[:, -1].astype(float)*edges[-1]
            np.testing.assert_allclose(np.maximum(B-last, 0), d['rul'], atol=.001, rtol=0)
            c_b = ev.concordance_index_fast(-B, t, e)
            c_a = ev.concordance_index_fast(r, t, e)
            vals = [c_b,
                    ev.integrated_brier_score(S, t, e, grid, edges[1:]),
                    np.mean(ev.time_dependent_auc(S, t, e, grid, edges[1:])),
                    np.sqrt(np.mean(diff**2)), np.mean(abs(diff)), c_b, c_a]
            assert np.isfinite(vals).all()
            if name not in MODELS:
                np.testing.assert_allclose([c_a, *vals[1:5]], d['score'], atol=1e-6, rtol=0)
            risks[name].append(-B)
            archived[name].append(r)
            scores.append(dict(model=name, seed=seed, **dict(zip(KEYS, vals))))
    df = pd.DataFrame(scores)
    df.to_csv(OUT/'scores.csv', index=False)
    print(df.groupby('model')[KEYS].mean().round(7))
    paired(df, risks, ref, 'C_B', 'paired.csv')
    paired(df, archived, ref, 'C_A', 'paired_A.csv')


def paired(df, risks, d, metric, filename):
    # Every bootstrap weight is shared across all 3 seeds and models.
    order = d['id'].argsort()
    t, e = d['time'][order], d['event'][order].astype(bool)
    pairs = (t[e, None] < t[None, :]).astype('f')
    def credit(name):
        r = np.stack(risks[name])[:, order]
        delta = r[:, e, None]-r[:, None, :]
        return ((delta > 0)+.5*(delta == 0)).sum(axis=0)*pairs
    base = credit('SGS')
    mat = [(base-credit(m)).astype('f') for m in MODELS]
    idx = df.pivot(index='seed', columns='model', values=metric)
    observed = np.stack([idx.SGS-idx[m] for m in MODELS])
    point = observed.mean(1)
    np.testing.assert_allclose([q.sum(dtype=float)/pairs.sum()/3 for q in mat], point, atol=1e-10, rtol=0)
    rng = np.random.default_rng(2614396)
    reps = []
    for _ in range(100):
        w = np.stack([np.bincount(i, minlength=len(t)) for i in rng.integers(len(t), size=(100, len(t)))]).astype('f')
        def total(a):
            return ((w@a.T)*w[:, e]).sum(1, dtype=float)
        den = total(pairs)
        reps.append(np.stack([total(q)/den/3 for q in mat], axis=1))
    draws = np.concatenate(reps)
    assert draws.shape == (10000, 3) and np.isfinite(draws).all()
    p = (1+(abs(draws-point) >= abs(point)).sum(0))/10001
    perm = p.argsort()
    adj = np.empty_like(p)
    adj[perm] = np.minimum(1, np.maximum.accumulate(p[perm]*np.arange(3, 0, -1)))
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    result = pd.DataFrame(dict(baseline=list(MODELS), delta=point, low=lo, high=hi, p=p,
                               holm=adj, wins=(observed > 0).sum(1)))
    result.to_csv(OUT/filename, index=False)
    print(metric, result.to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1:] == ['--predict']:
        infer()
    elif sys.argv[1:] == ['--score']:
        verify_runs()
        score()
    else:
        raise SystemExit('Use --predict (GPU), then --score (CPU).')
