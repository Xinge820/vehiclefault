"""Compare each seed and inspection on exactly the B10 development roster."""
import json
import numpy as np
import pandas as pd
from sksurv.metrics import integrated_brier_score
from fit_r2 import HERE, SEEDS, MODELS, record
import score10 as s

OUT = HERE/'reports'
B16 = HERE.parents[1]/'semantic/shape_router/landmark/retention'
ARMS = (*MODELS, 'Times9', 'Coord', 'Anchor')
METRICS = s.COLS


def verified():
    entries = []
    sizes = [len(s.b.block(k)['id']) for k in s.b.TRAIN]
    for name in MODELS:
        for seed in SEEDS:
            ref = record('Times9', seed)
            meta = json.loads((HERE/f'models/{name}/run{seed}/verified.json').read_text())
            assert meta['arm'] == name and meta['seed'] == seed and meta['sha'] == ref['sha']
            steps = 0
            for j, value in enumerate(meta['history'], 1):
                steps += (sizes[(j-1) % 4]+127)//128
                selected = int(np.argmax(meta['history'][:j]))+1
                stop = j == 12 or (j >= 6 and j-selected >= 3)
                assert stop == (j == len(meta['history']))
                entries.append(dict(arm=name, seed=seed, epoch=j, plan_C120=value,
                                    selected=int(j == meta['epoch']), steps=steps,
                                    replay_max=meta['replay_max'], params=meta['params'],
                                    input_width=meta['width'], sha=meta['sha']))
            assert meta['epoch'] == selected and meta['best'] == max(meta['history'])
            assert meta['steps'] == steps and meta['replay_max'] <= 1e-6
            assert meta['orders'] == ([] if name == 'DeepSurv' else ref['orders'][:j])
    return pd.DataFrame(entries)


def curves(arm, seed, key, d, train_ref):
    if arm in ('Times9', 'Coord'):
        return s.curves(arm, seed, key, d)
    root = B16/'forced' if arm == 'Anchor' else HERE/'models'
    with np.load(root/f'{arm}/run{seed}/{key}.npz') as p:
        for field in ('age', 'id'):
            np.testing.assert_array_equal(p[field], d[field])
        if arm == 'Anchor':
            z = p['forced'].astype(float)[np.arange(len(d['id'])), p['router']]
            raw = np.exp(-np.logaddexp(0, z).cumsum(1))
        else:
            raw = p['S']
    _, mu, S = s.a.areas(raw, s.a.END)
    brier = d['wc']*S**2 + d['ws']*(1-S)**2
    ibs = s.a.trapezoid(brier, s.a.END, axis=1)/108
    val = s.a.Surv.from_arrays(d['hits'], np.minimum(121, d['u']))
    check = integrated_brier_score(train_ref, val, S, s.a.END)
    np.testing.assert_allclose(ibs.mean(), check, atol=1e-12, rtol=0)
    return -mu, 1-S[:, -1], ibs


def paired(results, draws):
    rng = np.random.default_rng(8134)
    counts = rng.multinomial(6, np.full(6, 1/6), size=1000)/6
    data = results.query("schedule == 'shift_mean'").set_index(['arm', 'seed'])
    rows, primary = [], []
    for arm in MODELS:
        raw = np.stack([np.mean([draws[k, 'Coord', i]-draws[k, arm, i]
                                 for k in s.b.KEYS[1:]], axis=0) for i in SEEDS])
        for j, metric in enumerate(METRICS):
            dif = np.array([data.at[('Coord', i), metric]-data.at[(arm, i), metric] for i in SEEDS])
            fixed = raw[:, j].mean(0)
            joint = np.einsum('ij,ji->i', counts, raw[:, j])
            lo, hi = np.quantile(fixed, [.025, .975])
            jl, jh = np.quantile(joint, [.025, .975])
            row = dict(arm='Coord', control=arm, metric=metric, delta=dif.mean(),
                       wins=int((dif > 0 if j < 2 else dif < 0).sum()),
                       low=lo, high=hi, joint_low=jl, joint_high=jh)
            rows.append(row)
            if j == 0:
                primary.append((row, fixed))
    effect = np.array([r['delta'] for r, _ in primary])
    sample = np.stack([v for _, v in primary])
    se = sample.std(1, ddof=1)
    z = np.max(abs(sample-effect[:, None])/se[:, None], axis=0)
    critical = np.quantile(z, .95)
    for (row, _), sd in zip(primary, se):
        delta = row['delta']
        row.update(sim_low=delta-critical*sd, sim_high=delta+critical*sd,
                   p_family=(1+(z >= abs(delta)/sd).sum())/(len(z)+1))
    return pd.DataFrame(rows)


def run():
    meta = verified()
    data = s.cohorts()
    tr = s.b.block('train0')
    train_ref = s.a.Surv.from_arrays(tr['event'], tr['u'])
    weights = s.grid.paired_weights(data)
    rows, draws = [], {}
    for k, d in data.items():
        for arm in ARMS:
            bootstrap = k != 'plan' and arm in (*MODELS, 'Coord')
            for seed in SEEDS:
                pred = curves(arm, seed, k, d, train_ref)
                val, draw = s.values(d, d['bands']['all'], pred, weights[k] if bootstrap else None)
                rows.append(dict(schedule=k, arm=arm, seed=seed, **dict(zip(METRICS, val))))
                if bootstrap:
                    draws[k, arm, seed] = draw
        print('Scored', k, flush=True)
    scores = pd.DataFrame(rows)
    shifted = scores.query("schedule != 'plan'").groupby(['arm', 'seed'], as_index=False)[METRICS].mean()
    scores = pd.concat([scores, shifted.assign(schedule='shift_mean')], ignore_index=True)
    index = ['schedule', 'arm', 'seed']
    for base, arms in [(s.HERE, ['Times9', 'Coord']), (B16, ['Anchor'])]:
        ref = pd.read_csv(base/'reports/scores.csv')
        ref = ref[(ref.band == 'all') & ref.arm.isin(arms)].set_index(index)
        assert len(ref) == 30*len(arms)
        np.testing.assert_allclose(scores.set_index(index).loc[ref.index, METRICS],
                                   ref[METRICS], atol=1e-10, rtol=0)
    selected = meta.query('selected == 1').set_index(['arm', 'seed'])
    plan = scores.query("schedule == 'plan'").set_index(['arm', 'seed'])
    np.testing.assert_allclose(plan.loc[selected.index, 'C120'], selected.plan_C120, atol=1e-12, rtol=0)
    OUT.mkdir(exist_ok=True)
    meta.to_csv(OUT/'history.csv', index=False)
    scores.to_csv(OUT/'scores.csv', index=False)
    paired(scores, draws).to_csv(OUT/'paired.csv', index=False)
    print(shifted.groupby('arm')[METRICS].mean().round(7))


if __name__ == '__main__':
    run()
