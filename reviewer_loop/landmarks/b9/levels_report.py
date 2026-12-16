"""Score the paired input diagnostic separately from B9."""
from unittest.mock import patch
import argparse
import numpy as np
import pandas as pd
from levels9 import DUAL,TIMES,b,HERE,PREV
from report9 import grid,supplement,family


def report(seeds):
    rows = []
    refs = ['TimesStart','Start']
    for seed in seeds:
        run = f'run{seed}'
        for arm,ref in [(DUAL,'Start'),(TIMES,'TimesStart')]:
            m = b.dual.record(HERE/'models'/arm/run)
            assert m['epoch']==np.argmax(m['history'])+1 and m['replay_max']<=1e-6
            assert m['seed']==seed and m['arm']==arm
            for key in b.KEYS:
                src = PREV/'predictions'/ref/run/(key+'.npz')
                dst = HERE/'predictions'/ref/run/src.name
                dst.parent.mkdir(exist_ok=True,parents=True)
                with np.load(src) as refpred, np.load(HERE/'predictions'/arm/run/src.name) as pred:
                    for k in ('id','age','teacher') if arm==DUAL else ('id','age'):
                        np.testing.assert_array_equal(refpred[k],pred[k])
                    if not dst.exists():
                        np.savez(dst,**{k:refpred[k] for k in ('id','age','S')})
                    with np.load(dst) as copy:
                        np.testing.assert_array_equal(refpred['S'],copy['S'])
            rows.append(dict(arm=arm,seed=seed,epoch=m['epoch'],epochs=len(m['orders']),
                             params=m['params'],replay=m['replay_max'],best=m['best']))
    dest = HERE/('screen' if len(seeds)==1 else 'expanded')
    draws = {}
    with patch.object(grid,'HERE',HERE),patch.object(supplement,'HERE',HERE):
        scores,means,paired = grid.evaluate(refs+[TIMES,DUAL],seeds,dest,paired_draws=draws)
        supplement.supplemental(dest)
    keys = ['arm','seed','schedule']
    old = pd.read_csv(PREV/'reports/scores.csv').set_index(keys)
    controls = scores[scores.arm.isin(refs)].set_index(keys)
    cols = list(grid.METRICS)
    np.testing.assert_allclose(controls[cols],old.loc[controls.index,cols],atol=1e-10,rtol=0)
    meta = pd.DataFrame(rows)
    base = meta.merge(scores[scores.schedule=='plan'],on=['arm','seed'],validate='1:1')
    np.testing.assert_allclose(base.best,base.C120,atol=1e-10,rtol=0)
    meta.to_csv(dest/'verified.csv',index=False)
    family(paired,draws,[DUAL],control=TIMES).to_csv(dest/'matched.csv',index=False)
    sub = scores[(scores.schedule=='shift_mean')&(scores.seed==42)].set_index('arm')
    print(sub[cols])
    passed = sub.loc[DUAL,'C_mean120']>sub.loc[['Start',TIMES],'C_mean120'].max() and (
        sub.loc[DUAL,'IBS']<=sub.loc['Start','IBS']+.0005)
    print('Expansion criterion:',bool(passed))
    return bool(passed)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--expanded',action='store_true')
    args = p.parse_args()
    if args.expanded:
        if not report([42]):
            p.error('The screen did not qualify for additional seeds.')
        report(b.SEEDS)
    else:
        report([42])
