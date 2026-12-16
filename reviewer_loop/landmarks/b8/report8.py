"""Re-score all arms against the existing, matched B7 predictors."""
from pathlib import Path
import argparse
from unittest.mock import patch
import sys
import json
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
B7=HERE.parent/'b7'
sys.path.insert(0,str(B7))
from data7 import block,KEYS,SEEDS
import score_grid as grid
import supplement

REF=['DeepSurv','DeepHit','Dynamic-DeepHit','Dual7','TimesNet7']
EXTRA='TimesStart'


def verify(arms,seeds):
    rows=[]
    for seed in seeds:
        run=f'run{seed}'
        ref=json.loads((B7/'models/TimesNet7'/run/'verified.json').read_text())
        for arm in REF+arms:
            src=B7 if arm in REF else HERE
            m=json.loads((src/'models'/arm/run/'verified.json').read_text())
            assert m['seed']==seed and m['replay_max']<=1e-6
            assert m['epoch']==np.argmax(m['history'])+1 and m['sha']==ref['sha']
            if arm in arms:
                n=min(len(m['orders']),len(ref['orders']))
                assert n>=6 and m['orders'][:n]==ref['orders'][:n]
                assert m['regression_weight']==ref['regression_weight']
            rows.append(dict(arm=arm,seed=seed,best=m['best'],epoch=m['epoch'],
                             epochs=len(m['history']),replay=m['replay_max'],
                             params=m.get('params',m.get('parameters'))))
            for key in KEYS:
                d=block(key)
                path=Path('predictions')/arm/run/(key+'.npz')
                with np.load(src/path) as f:
                    for field in ('age','id'):
                        np.testing.assert_array_equal(f[field],d[field])
                    if arm==EXTRA:
                        assert len(m['history'])<=12
                    elif arm in arms:
                        with np.load(B7/'predictions/Dual7'/run/path.name) as p:
                            np.testing.assert_array_equal(p['teacher'],f['teacher'])
                    elif not (HERE/path).exists():
                        (HERE/path).parent.mkdir(parents=True,exist_ok=True)
                        np.savez(HERE/path,id=d['id'],age=d['age'],S=f['S'])
                    else:
                        with np.load(HERE/path) as copy:
                            np.testing.assert_array_equal(copy['S'],f['S'])
    return pd.DataFrame(rows)


def family(paired,draws,arms,control='TimesNet7'):
    tab=paired[paired.arm.isin(arms)&(paired.control==control)&
               paired.schedule.isin(['plan','shift_mean'])].copy()
    assert len(tab)==8*len(arms)
    x=np.stack([draws[r.schedule,r.arm,r.control,r.metric] for r in tab.itertuples()])
    sd=x.std(1,ddof=1)
    effect=tab.delta.to_numpy()
    dev=np.abs(x-effect[:,None])/sd[:,None]
    mx=dev.max(0)
    q=np.quantile(mx,.95)
    tab['sim_low']=effect-q*sd
    tab['sim_high']=effect+q*sd
    tab['p_family']=(1+(mx[None,:]>=abs(effect/sd)[:,None]).sum(1))/(1+len(mx))
    return tab


def main(arms,seeds,dest,extra=False):
    models=([EXTRA] if extra else [])+arms
    verify_table=verify(models,seeds)
    draws={}
    with patch.object(grid,'HERE',HERE),patch.object(supplement,'HERE',HERE):
        scores,means,paired=grid.evaluate(REF+models,seeds,dest,paired_draws=draws)
        supplement.supplemental(dest)
    check=scores[scores.schedule=='plan'].merge(verify_table,on=['arm','seed'],validate='1:1')
    np.testing.assert_allclose(check.C120,check.best,atol=1e-10)
    orig=pd.read_csv(B7/'reports/scores.csv').set_index(['arm','seed','schedule'])
    current=scores[scores.arm.isin(REF)].set_index(['arm','seed','schedule'])
    np.testing.assert_allclose(current[list(grid.METRICS)],orig.loc[current.index,list(grid.METRICS)],atol=1e-10)
    tab=family(paired,draws,arms)
    verify_table.to_csv(dest/'verified.csv',index=False)
    scores.groupby(['schedule','arm'])[list(grid.METRICS)].std().to_csv(dest/'sd.csv')
    tab.to_csv(dest/'matched.csv',index=False)
    print(tab.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=['Clock','Start'],default=['Clock','Start'])
    p.add_argument('--extra',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--dest',type=Path,default=HERE/'reports')
    args=p.parse_args()
    main(args.arms,args.seeds,args.dest,args.extra)
