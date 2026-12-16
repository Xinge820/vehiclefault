"""B5 scoring including paired resampling, with B6 outputs isolated from B5."""
from unittest.mock import patch
import argparse
import json
import pandas as pd
import numpy as np
from data_b6 import HERE, B5, SEEDS, KEYS, check
import score_grid as grid
import supplement

ORIGINAL = ('TimesNet','B3','Combined')
BASELINES = ('DeepSurv','DeepHit','Dynamic-DeepHit')
DEFAULT = (*ORIGINAL,*BASELINES,'TimesNetCal','B3Cal','CombinedCal',
           'TimesNetHead','B3Head','CombinedHead','TimesNetPool','CombinedPool')


def simultaneous(draws, paired, dest):
    """Keep both pointwise and familywise intervals for symmetric TimesNet comparisons."""
    rows = []
    centered = []
    for row in paired.itertuples(index=False):
        k,arm,ref,metric = row.schedule,row.arm,row.control,row.metric
        if k not in ('plan','shift_mean') or not arm.startswith('Combined'):
            continue
        if ref != arm.replace('Combined','TimesNet'):
            continue
        d = draws[k,arm,ref,metric]
        se = d.std(ddof=1)
        assert se>0
        centered.append((d-row.delta)/se)
        rows.append(dict(schedule=k,arm=arm,reference=ref,metric=metric,delta=row.delta,
                         low=row.low,high=row.high,se=se,wins=row.wins))
    if not rows:
        return
    max_abs = np.max(np.abs(centered),axis=0)
    q = np.quantile(max_abs,.95)
    df = pd.DataFrame(rows)
    df['sim_low'] = df.delta-q*df.se
    df['sim_high'] = df.delta+q*df.se
    threshold = np.abs(df.delta / df.se).to_numpy()[:,None]
    df['p_boot'] = (1+(np.abs(centered)>=threshold).sum(1))/(1+len(max_abs))
    df['p_family'] = (1+(max_abs[None,:]>=threshold).sum(1))/(1+len(max_abs))
    df.to_csv(dest/'matched.csv',index=False)


def evaluate(arms,dest):
    sha = check()
    dest.mkdir(exist_ok=True,parents=True)
    verified = []
    for arm in arms:
        for seed in SEEDS:
            if arm in ORIGINAL:
                path = HERE/'cache'/arm/f'run{seed}/verified.json'
            else:
                path = HERE/'models'/arm/f'run{seed}/verified.json'
            record = json.loads(path.read_text())
            assert record['seed']==seed and record['sha']==sha
            row = dict(arm=arm,seed=seed,epoch=record['epoch'])
            if arm in BASELINES:
                row.update(epochs_run=len(record['history']),replay_max=record['replay_max'],
                           parameters=record['parameters'],selection=record['best'])
            elif arm in ORIGINAL:
                row['replay_max']=max(record['errors'].values())
            else:
                row.update(slope=record['slope'],features=record['width'])
            verified.append(row)
    pd.DataFrame(verified).to_csv(dest/'verified.csv',index=False)
    draws = {}
    with patch.object(grid,'HERE',HERE),patch.object(supplement,'HERE',HERE):
        scores,means,paired = grid.evaluate(list(arms),SEEDS,dest,paired_draws=draws)
        supplement.supplemental(dest)
    simultaneous(draws,paired,dest)
    for arm in set(ORIGINAL) & set(arms):
        old = pd.read_csv(B5/'reports/scores.csv')
        def ordered(df):
            return df[df.arm==arm].set_index(['seed','schedule']).sort_index()
        pd.testing.assert_frame_equal(ordered(scores),ordered(old),atol=1.e-10,rtol=1.e-10)
    spread = scores.groupby(['schedule','arm'])[list(grid.METRICS)].std()
    spread.to_csv(dest/'sd.csv')
    print('Validated',len(arms),'arms,',len(KEYS),'schedules,',len(SEEDS),'seeds.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=DEFAULT)
    p.add_argument('--out',default='reports')
    args = p.parse_args()
    evaluate(args.arms,HERE/args.out)
