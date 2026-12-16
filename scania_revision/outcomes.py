"""Descriptive outcome checks separate clinical order of risk scores from expert IDs."""
import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator
from train import HERE,PILOT

def tabulate(a,b,u,e):
    labels=np.unique(a)
    rows=[]
    for label in labels:
        mask=a==label
        times,s,ci=kaplan_meier_estimator(e[mask],u[mask],conf_type='log-log')
        i=np.searchsorted(times,120,side='right')-1
        if i<0 or times[-1]<120:
            estimate,low,high=[np.nan]*3
        else:
            estimate,low,high=1-s[i],1-ci[1,i],1-ci[0,i]
        rows.append(dict(group=int(label),vehicles=mask.sum(),observed_events=(e[mask]&(u[mask]<=120)).sum(),
            observed_beyond=(u[mask]>120).sum(),avg_prediction=b[mask].mean(),km120=estimate,lower=low,upper=high))
    return pd.DataFrame(rows)

def main(root):
    data=np.load(PILOT/'development.npz')
    u,e=data['val_u'],data['val_event']
    tables=[]
    for seed in (42,1,2):
        p=root/f'run{seed}'/'V2.npz'
        pred=np.load(p)
        np.testing.assert_array_equal(data['val_id'],pred['id'])
        risk=1-pred['S'][:,-1]
        # Equal-count groups of predictions without using follow-up labels.
        quintiles=pd.qcut(risk,5,labels=False)+1
        for label,group in [('score_quintile',quintiles),('teacher',pred['teacher']),('router',pred['router'])]:
            table=tabulate(group,risk,u,e)
            assert table.vehicles.sum()==len(u) and table.observed_events.sum()==186
            tables.append(table.assign(kind=label,seed=seed))
    result=pd.concat(tables)
    result.to_csv(root/'outcomes.csv',index=False)
    print(result.round(4).to_string(index=False))
if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    main(p.parse_args().root)


