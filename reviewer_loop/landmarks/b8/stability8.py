"""Descriptive paired sensitivity to resampling the three seeds and the vehicles."""
from report8 import HERE,grid,SEEDS,KEYS
import numpy as np
import pandas as pd


def run(arms,dest,ref='TimesNet7',root=HERE):
    data={k:grid.get(k) for k in KEYS}
    weights=grid.paired_weights(data)
    original=pd.read_csv(dest/'matched.csv')
    # Keep resampling coupled between all models, metrics and calendars.
    n=next(iter(weights.values())).shape[0]
    rng=np.random.default_rng(8134)
    counts=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=n)/len(SEEDS)
    rows=[]
    for arm in [ref,*arms]:
        blocks=[]
        for key,d in data.items():
            u,e=d['u'],d['event']
            mask=grid.a.event_mask(u,e)
            w=weights[key]
            wm=w[:,mask]
            samples=[]
            for seed in SEEDS:
                with np.load(root/'predictions'/arm/f'run{seed}'/(key+'.npz')) as p:
                    np.testing.assert_array_equal(d['id'],p['id'])
                    np.testing.assert_array_equal(d['age'],p['age'])
                    mu=grid.a.areas(p['S'],grid.a.END)[1]
                c=grid.a.boot([-mu],u,e,120,w)[1]
                err=(mu[mask]-u[mask])**2
                rmse=np.sqrt((wm@err)/wm.sum(1))
                samples.append([c,rmse])
            blocks.append(samples)
        x=np.array(blocks)
        if arm==ref:
            baseline=x
            continue
        for k,mat in [('plan',x[0]-baseline[0]),('shift_mean',(x[1:]-baseline[1:]).mean(0))]:
            for i,metric in enumerate(['C_mean120','event_RMSE']):
                match=original[(original.arm==arm)&(original.schedule==k)&(original.metric==metric)].iloc[0]
                changes=mat[:,i,:]
                fixed=changes.mean(0)
                np.testing.assert_allclose(np.quantile(fixed,[.025,.975]),[match.low,match.high],atol=5e-7)
                joint=np.einsum('ij,ji->i',counts,changes)
                lo,hi=np.quantile(joint,[.025,.975])
                per_seed=np.array([match['delta_'+str(s)] for s in SEEDS])
                leave_one=(per_seed.sum()-per_seed)/(len(SEEDS)-1)
                rows.append(dict(arm=arm,schedule=k,metric=metric,delta=match.delta,
                                 fixed_low=match.low,fixed_high=match.high,
                                 resampled_low=lo,resampled_high=hi,
                                 omit_one_min=leave_one.min(),omit_one_max=leave_one.max()))
    result=pd.DataFrame(rows)
    result.to_csv(dest/'stability.csv',index=False)
    print(result.to_string(index=False))


if __name__=='__main__':
    run(['Clock','Start'],HERE/'reports')
