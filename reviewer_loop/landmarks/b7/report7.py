"""Locked primary comparison. Reuse B5/B6 score definitions and shared vehicle draws."""
import json
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from data7 import HERE, old, KEYS, SEEDS, block
import score_grid as grid
import supplement

PRIMARY = ['TimesNet7','Dual7']
BASE = ['DeepSurv','DeepHit','Dynamic-DeepHit']
PAST = ['TimesNet','Combined','TimesNetPool','CombinedPool']


def check_models(arms,seeds):
    rows = []
    for seed in seeds:
        orders = []
        for arm in arms:
            folder = HERE/'models'/arm/f'run{seed}'
            m = json.loads((folder/'verified.json').read_text())
            assert m['replay_max'] <= 1e-6 and m['seed']==seed
            assert m['epoch']==1+np.argmax(m['history'])
            if arm in PRIMARY:
                orders.append(m['orders'])
            rows.append(dict(arm=arm,seed=seed,epoch=m['epoch'],epochs=len(m['history']),
                             C120=m['best'],replay_max=m['replay_max'],
                             parameters=m.get('params',m.get('parameters')),weight=m.get('regression_weight'),
                             local_factor=m.get('init',{}).get('factor')))
            for key in KEYS:
                src = HERE/'predictions'/arm/folder.name/(key+'.npz')
                with np.load(src) as p:
                    d = block(key)
                    for k in ('age','id'):
                        np.testing.assert_array_equal(p[k],d[k])
                    if arm=='Dual7':
                        with np.load(old.B5/'predictions/B3'/folder.name/src.name) as ref:
                            np.testing.assert_array_equal(p['teacher'],ref['teacher'])
        n = min(map(len,orders))
        assert n>=6 and orders[0][:n]==orders[1][:n]
    return pd.DataFrame(rows)


def simultaneous(draws,paired):
    chosen = paired[(paired.arm=='Dual7') & (paired.control=='TimesNet7') &
                    paired.schedule.isin(['plan','shift_mean'])].copy()
    assert len(chosen)==8
    arr = np.stack([draws[r.schedule,r.arm,r.control,r.metric] for r in chosen.itertuples()])
    se = arr.std(axis=1,ddof=1)
    assert (se>0).all()
    effect = chosen.delta.to_numpy()
    standardized = np.abs((arr-effect[:,None])/se[:,None])
    max_abs = standardized.max(0)
    q = np.quantile(max_abs,.95)
    chosen['sim_low'] = effect-q*se
    chosen['sim_high'] = effect+q*se
    stat = abs(effect/se)[:,None]
    chosen['p_boot'] = (1+(standardized>=stat).sum(1))/(1+len(max_abs))
    chosen['p_family'] = (1+(max_abs[None,:]>=stat).sum(1))/(1+len(max_abs))
    return chosen


def previous(arms,seeds):
    for name in arms:
        for seed in seeds:
            for key in KEYS:
                rel = Path('predictions')/name/f'run{seed}'/(key+'.npz')
                d = block(key)
                with np.load(old.HERE/rel) as f:
                    np.testing.assert_array_equal(f['id'],d['id'])
                    np.testing.assert_array_equal(f['age'],d['age'])
                    with patch.object(old,'HERE',HERE):
                        old.save(name,seed,key,d,f['S'])


def score(dest,seeds=SEEDS,controls=True):
    methods = (BASE if controls else [])+PRIMARY
    verified = check_models(methods,seeds)
    previous(PAST,seeds)
    draws = {}
    with patch.object(grid,'HERE',HERE),patch.object(supplement,'HERE',HERE):
        scores,means,paired = grid.evaluate(PAST+methods,seeds,dest,paired_draws=draws)
        supplement.supplemental(dest)
    for row in verified.itertuples():
        same = scores[(scores.schedule=='plan')&(scores.arm==row.arm)&(scores.seed==row.seed)]
        np.testing.assert_allclose(row.C120,same.C120.item(),atol=1e-10)
    verified.to_csv(dest/'verified.csv',index=False)
    scores.groupby(['schedule','arm'])[list(grid.METRICS)].std().to_csv(dest/'sd.csv')
    matched = simultaneous(draws,paired)
    matched.to_csv(dest/'matched.csv',index=False)
    print(matched.to_string(index=False))


if __name__=='__main__':
    score(HERE/'reports')
