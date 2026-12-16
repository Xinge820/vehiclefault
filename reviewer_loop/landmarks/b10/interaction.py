"""Compare both branch corrections with each one alone on the same trained weights."""
import numpy as np
import pandas as pd
from score10 import HERE, FIRST, NEW, SEEDS, TRIAL, cohorts, grid, b, a
from predict10 import MODES

CONTRASTS = {'joint-original':(1,-1,0,0),'joint-global':(1,0,-1,0),
             'joint-local':(1,0,0,-1),'interaction':(1,1,-1,-1)}
ORDER = ('joint','original','global','local')


def run():
    data = cohorts()
    weights = grid.paired_weights(data)
    rows = []
    for arm in ['Dual9',TRIAL]:
        m = pd.read_csv(HERE/'replay'/(arm+'_modes.csv')).set_index(['seed','schedule','mode'])
        stats = []
        for seed in SEEDS:
            all_modes = []
            for mode in ORDER:
                schedules = []
                for key in b.KEYS[1:]:
                    d = data[key]
                    take = d['bands']['short']
                    path = HERE/'interventions'/arm/f'run{seed}'/key/(mode+'.npz')
                    with np.load(path) as f:
                        np.testing.assert_array_equal(f['id'],d['id'][take])
                        np.testing.assert_array_equal(f['age'],d['age'][take])
                        c,draws,_ = a.boot([-a.restricted_mean(f['S'])],d['u'][take],d['event'][take],
                                           120,weights[key][:,take].copy())
                    np.testing.assert_allclose(m.loc[(seed,key,mode),'C_mean120'],c,atol=1e-10,rtol=0)
                    schedules.append(np.r_[c,draws])
                all_modes.append(np.mean(schedules,axis=0))
            stats.append(all_modes)
        stats = np.array(stats)
        for label,subset in [('all',SEEDS),('original',FIRST),('additional',NEW)]:
            x = stats[[SEEDS.index(s) for s in subset]]
            for key,contrast in CONTRASTS.items():
                result = np.einsum('ijk,j->ik',x,contrast)
                effect = result[:,0]
                lo,hi = np.quantile(result[:,1:].mean(0),[.025,.975])
                rows.append(dict(arm=arm,cohort=label,comparison=key,delta=effect.mean(),
                                 low=lo,high=hi,sd=effect.std(ddof=1),positive=int((effect>0).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/'replay/interaction.csv',index=False)
    print(table[table.cohort=='all'].round(6).to_string(index=False))


if __name__=='__main__':
    run()
