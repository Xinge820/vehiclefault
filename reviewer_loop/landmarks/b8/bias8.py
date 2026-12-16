"""Explain RMSE changes by bias and dispersion without refitting predictions."""
from report8 import HERE,grid,SEEDS,KEYS
import pandas as pd
import numpy as np


def inspect(key,seed,arms):
    d=grid.get(key)
    hits=grid.a.event_mask(d['u'],d['event'])
    out=[]
    for arm in ['TimesNet7',*arms]:
        with np.load(HERE/'predictions'/arm/f'run{seed}'/(key+'.npz')) as p:
            np.testing.assert_array_equal(p['id'],d['id'])
            np.testing.assert_array_equal(p['age'],d['age'])
            mu=grid.a.areas(p['S'],grid.a.END)[1]
            risk=1-p['S'][:,-1]
        err=mu[hits]-d['u'][hits]
        rmse=np.sqrt(np.mean(err**2))
        if arm=='TimesNet7':
            r0,m0,e0=rmse,mu,err
            continue
        bias=(err.mean()**2-e0.mean()**2)/(r0+rmse)
        spread=(err.var()-e0.var())/(r0+rmse)
        np.testing.assert_allclose(bias+spread,rmse-r0,atol=1e-10)
        out.append(dict(arm=arm,seed=seed,schedule=key,risk120=risk.mean(),
                        delta_time_all=(mu-m0).mean(),delta_time_repaired=(mu-m0)[hits].mean(),
                        delta_rmse=rmse-r0,bias_part=bias,dispersion_part=spread))
    return out


def run(dest):
    scores=pd.read_csv(dest/'scores.csv')
    arms=['Clock','Start']
    if 'TimesStart' in set(scores.arm):
        arms.append('TimesStart')
    frame=pd.DataFrame([row for k in KEYS for s in SEEDS for row in inspect(k,s,arms)])
    ref=scores.pivot(index=['schedule','seed'],columns='arm',values='event_RMSE')
    for row in frame.itertuples():
        group=ref.loc[(row.schedule,row.seed)]
        np.testing.assert_allclose(group[row.arm]-group.TimesNet7,row.delta_rmse,atol=1e-10)
    frame.to_csv(dest/'bias.csv',index=False)
    print(frame[frame.schedule!='plan'].groupby('arm').mean(numeric_only=True).T)


if __name__=='__main__':
    run(HERE/'reports')
