"""Recalculate B8 controls, B9 averages and same-epoch controls on identical cars."""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'b8'
sys.path.insert(0, str(PREV))
from report8 import family, grid, supplement, SEEDS, KEYS
import stability8

REF = ['DeepSurv', 'DeepHit', 'Dynamic-DeepHit', 'TimesStart', 'Start']
BASE = {'Times9': 'TimesStart', 'Dual9': 'Start'}


def verify(seeds):
    rows = []
    for seed in seeds:
        run = f'run{seed}'
        for arm in REF:
            for key in KEYS:
                path = Path('predictions')/arm/run/(key+'.npz')
                with np.load(PREV/path) as src:
                    if not (HERE/path).exists():
                        (HERE/path).parent.mkdir(exist_ok=True, parents=True)
                        np.savez(HERE/path, **{k: src[k] for k in ('id','age','S')})
                    with np.load(HERE/path) as copy:
                        for field in ('id','age','S'):
                            np.testing.assert_array_equal(src[field], copy[field])
        orders = []
        for arm, ref in BASE.items():
            m = json.loads((HERE/'models'/arm/run/'verified.json').read_text())
            old = json.loads((PREV/'models'/ref/run/'verified.json').read_text())
            assert m['arm']==arm and m['seed']==seed
            for field in ('sha','regression_weight','params','seed'):
                assert m[field]==old[field]
            epoch = m['epoch']
            assert epoch==1+np.argmax(m['history'])
            assert 6<=len(m['history'])==len(m['instant'])==len(m['orders'])<=12
            for other in [old['orders'], orders]:
                n = min(len(other),len(m['orders']))
                assert m['orders'][:n]==other[:n]
            orders = m['orders']
            n = min(len(old['orders']),len(orders))
            diff = np.max(np.abs(np.subtract(m['instant'][:n],old['history'][:n])))
            assert n==m['shared_epochs'] and diff==m['max_trajectory_delta']
            for suffix in ('','Raw'):
                replay = m['replay_max'+suffix]
                assert replay<=1e-6
                for key in KEYS:
                    path = Path('predictions')/(arm+suffix)/run/(key+'.npz')
                    with np.load(HERE/path) as f, np.load(PREV/'predictions'/ref/run/path.name) as src:
                        for field in (['id','age','teacher'] if arm=='Dual9' else ['id','age']):
                            np.testing.assert_array_equal(src[field],f[field])
                score = m['instant'][epoch-1] if suffix else m['best']
                rows.append(dict(arm=arm+suffix,seed=seed,epoch=epoch,epochs=len(orders),
                                 plan_C120=score,params=m['params'],replay=replay,
                                 shared_epochs=n,trajectory_diff=diff))
    return pd.DataFrame(rows)


def main(seeds,dest):
    verified = verify(seeds)
    arms = REF+[arm+'Raw' for arm in BASE]+list(BASE)
    draws = {}
    with patch.object(grid,'HERE',HERE), patch.object(supplement,'HERE',HERE):
        scores,means,paired = grid.evaluate(arms,seeds,dest,paired_draws=draws)
        supplement.supplemental(dest)
    index = ['arm','seed','schedule']
    actual = scores[scores.arm.isin(REF)].set_index(index)
    old = pd.read_csv(PREV/'reports/scores.csv').set_index(index)
    cols = list(grid.METRICS)
    np.testing.assert_allclose(actual[cols],old.loc[actual.index,cols],atol=1e-10,rtol=0)
    plan = scores[scores.schedule=='plan'].merge(verified,on=['seed','arm'],validate='1:1')
    assert len(plan)==len(verified)
    np.testing.assert_allclose(plan.C120,plan.plan_C120,atol=1e-10,rtol=0)
    verified.to_csv(dest/'verified.csv',index=False)
    scores.groupby(['schedule','arm'])[cols].std().to_csv(dest/'sd.csv')
    matched = family(paired,draws,['Dual9'],control='Times9')
    matched.to_csv(dest/'matched.csv',index=False)
    print(matched.to_string(index=False))
    if tuple(seeds)==tuple(SEEDS):
        stability8.run(['Dual9'],dest,ref='Times9',root=HERE)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--dest',type=Path)
    args = p.parse_args()
    if tuple(args.seeds)!=tuple(SEEDS) and (args.dest or HERE/'reports').resolve()==HERE/'reports':
        p.error('Partial results require a separate --dest')
    main(args.seeds,args.dest or HERE/'reports')
