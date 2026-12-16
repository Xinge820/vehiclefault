"""Post-hoc sensitivity of the fixed six-seed effects to individual vehicles."""
import numpy as np
import pandas as pd
from score10 import HERE, ARMS, SEEDS, cohorts, curves, a, b


def remove_endpoint(matrix,first):
    # A comparable pair disappears if either of the two vehicles disappears.
    affected = matrix.sum(axis=0)
    affected[first] += matrix.sum(axis=1)
    return matrix.sum()-affected


def assess():
    data = cohorts()
    keys = b.KEYS[1:]
    scores = pd.read_csv(HERE/'reports/scores.csv')
    summary = []
    for band in ('all','short'):
        ids = np.unique(np.concatenate([data[k]['id'][data[k]['bands'][band]] for k in keys]))
        observed = np.zeros(len(ids),bool)
        loo,normal = [],[]
        for key in keys:
            d = data[key]
            select = d['bands'][band]
            ix,pairs = a.matrices(d['u'][select],d['event'][select])
            pos = np.searchsorted(ids,d['id'][select])
            observed[pos[ix]] = True
            den = remove_endpoint(pairs,ix)
            assert (den>0).all()
            arm_loo,arm_point = [],[]
            for arm in ARMS:
                credit = np.mean([a.credit(curves(arm,s,key,d)[0][select],ix,pairs) for s in SEEDS],axis=0)
                full = credit.sum()/pairs.sum()
                x = np.full(len(ids),full)
                x[pos] = remove_endpoint(credit,ix)/den
                arm_loo.append(x)
                arm_point.append(full)
            loo.append(arm_loo)
            normal.append(arm_point)
        point = np.array(normal)
        removed = np.mean(loo,axis=0)
        for j,control in enumerate(ARMS[:2]):
            sub = scores[(scores.band==band)&(scores.schedule=='shift_mean')].pivot(index='seed',columns='arm',values='C_mean120')
            seed_effect = sub.Coord-sub[control]
            full = seed_effect.mean()
            np.testing.assert_allclose(full,(point[:,2]-point[:,j]).mean(),rtol=0,atol=1e-10)
            omit_seed = (seed_effect.sum()-seed_effect)/(len(SEEDS)-1)
            omit_schedule = (3*full-(point[:,2]-point[:,j]))/2
            delta = removed[2]-removed[j]
            summary.append(dict(band=band,control=control,delta=full,unique=len(ids),repairs=observed.sum(),
                                vehicle_min=delta.min(),vehicle_max=delta.max(),
                                repaired_min=delta[observed].min(),repaired_max=delta[observed].max(),
                                seed_min=omit_seed.min(),seed_max=omit_seed.max(),
                                schedule_min=omit_schedule.min(),schedule_max=omit_schedule.max()))
    result = pd.DataFrame(summary)
    result.to_csv(HERE/'reports/omit_one.csv',index=False)
    print(result.round(6).to_string(index=False))


if __name__=='__main__':
    assess()
