"""Replay the shared decoder on every published model/seed/calendar in B5–B8."""
from pathlib import Path
import numpy as np
import pandas as pd
from report8 import HERE,grid,KEYS


def audit(root):
    table=pd.read_csv(root/'reports/scores.csv')
    rows=[]
    for key in KEYS:
        d=grid.get(key)
        u,e=d['u'],d['event']
        hit=grid.a.event_mask(u,e)
        for rec in table.loc[table.schedule==key].itertuples():
            path=root/'predictions'/rec.arm/f'run{rec.seed}'/(key+'.npz')
            with np.load(path) as f:
                np.testing.assert_array_equal(f['id'],d['id'])
                np.testing.assert_array_equal(f['age'],d['age'])
                s=f['S']
            mu=grid.a.restricted_mean(s)
            prev=6*(1+2*s[:,:-1].sum(1)+s[:,-1])
            mass=-np.diff(np.c_[np.ones(len(s)),s],axis=1)
            mid=mass@(grid.a.END-6)+120*s[:,-1]
            np.testing.assert_allclose(mu,prev,rtol=0,atol=1e-10)
            np.testing.assert_allclose(mu,mid,rtol=0,atol=1e-10)
            c=grid.a.simple(-mu,u,e)
            err=mu[hit]-u[hit]
            rmse=np.sqrt((err**2).mean())
            np.testing.assert_allclose([c,rmse],[rec.C_mean120,rec.event_RMSE],atol=1e-10,rtol=0)
            rows.append(dict(version=root.name,arm=rec.arm,seed=rec.seed,schedule=key,
                             predictions=len(s),repairs=hit.sum(),max_abs_delta=abs(mu-prev).max(),
                             tail_check=abs(mu-mid).max(),abs_delta_C=abs(c-rec.C_mean120),
                             abs_delta_RMSE=abs(rmse-rec.event_RMSE)))
    return rows


if __name__=='__main__':
    data=pd.DataFrame([row for name in ('b5','b6','b7','b8') for row in audit(HERE.parent/name)])
    print(data.groupby('version').agg(dict(arm='nunique',predictions='sum',max_abs_delta='max',
                                           tail_check='max',abs_delta_C='max',abs_delta_RMSE='max')))
    print('Forecast rows, including reused controls:',data.predictions.sum())
    data.to_csv(HERE/'reports/rul_audit.csv',index=False)
