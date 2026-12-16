"""Post-hoc identification of the repair histories contributing to ranking changes."""
import numpy as np
import pandas as pd
from report9 import HERE, KEYS, SEEDS, grid
from data7 import block


def run():
    rows = []
    paired = pd.read_csv(HERE/'reports/paired.csv')
    ref = paired[(paired.arm=='Dual9')&(paired.control=='Times9')&
                 (paired.metric=='C_mean120')].set_index('schedule').delta
    for key in KEYS:
        d = block(key,True)
        index,pairs = grid.a.matrices(d['u'],d['event'])
        credit = {}
        for arm in ['Dual9','Times9']:
            values = []
            for seed in SEEDS:
                with np.load(HERE/'predictions'/arm/f'run{seed}'/(key+'.npz')) as p:
                    np.testing.assert_array_equal(p['id'],d['id'])
                    np.testing.assert_array_equal(p['age'],d['age'])
                    risk = -grid.a.restricted_mean(p['S'])
                    values.append(grid.a.credit(risk,index,pairs).sum(1))
            credit[arm] = np.mean(values,axis=0)
        counts = pairs.sum(1)
        n = d['valid'].sum(1)
        last = np.expm1(d['x'][np.arange(len(n)),n-1,0])
        stats = dict(age=(d['age'],[110,160]), visible=(n,[12,24]),
                     lag=(np.round(d['age']-last,3),[3,12]), time_to_event=(d['u'],[40,80]))
        for name,(values,cuts) in stats.items():
            g = np.searchsorted(cuts,values[index])
            contributions = []
            for j in range(3):
                mask = g==j
                total = counts[mask].sum()
                a,c = [v[mask].sum() for v in credit.values()]
                contributions.append((a-c)/counts.sum())
                rows.append(dict(schedule=key,variable=name,group=j,repairs=mask.sum(),pairs=total,
                                 share=total/counts.sum(),dual_C=a/total if total else np.nan,
                                 times_C=c/total if total else np.nan,
                                 contribution=contributions[-1]))
            np.testing.assert_allclose(sum(contributions),ref[key],atol=1e-10,rtol=0)
    table = pd.DataFrame(rows)
    table.to_csv(HERE/'reports/groups.csv',index=False)
    print(table.pivot(index=['variable','group'],columns='schedule',values='contribution').round(5))


if __name__=='__main__':
    run()
