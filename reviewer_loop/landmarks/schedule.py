"""One planned prediction age per vehicle. Development split only."""
from pathlib import Path
import hashlib, sys, argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PILOT=HERE.parents[1]/'scania_landmark_pilot'
sys.path.insert(0,str(PILOT))
from survey import DATA,split

AGES=(75,100,125)
SEED=20261216
H=120

def assign_age(vehicle_id):
    payload=f"scania-v1/{SEED}/{int(vehicle_id)}".encode('ascii')
    return AGES[int.from_bytes(hashlib.sha256(payload).digest(),'big')%len(AGES)]

def planned(ids,mode):
    if mode not in ('fixed100','scheduled'): raise ValueError(mode)
    ids=sorted(ids)
    if len(set(ids))!=len(ids): raise ValueError('Non-unique vehicle roster')
    return pd.Series([assign_age(i) for i in ids] if mode=='scheduled' else [100]*len(ids),
                     index=pd.Index(ids,name='vehicle_id'),name='age')

def prefix(rows,ages):
    a=rows.vehicle_id.map(ages)
    use=rows.loc[a.notna()&(rows.time_step<=a)].sort_values(['vehicle_id','time_step'])
    if (use.time_step<0).any() or use.duplicated(['vehicle_id','time_step']).any():
        raise ValueError('Unexpected age or non-unique readout')
    return use.reset_index(drop=True)

def label(ages,readouts,outcomes):
    early=prefix(readouts,ages)
    available=early.groupby('vehicle_id').time_step.agg(n='size',last='max')
    audit=ages.to_frame().join(available).join(outcomes[['Y','event']])
    if not (audit.event.isin([0,1]).all() and np.isfinite(audit.Y).all()):
        raise ValueError('Missing registry data')
    audit['n']=audit.n.fillna(0).astype(int)
    ended=audit.Y<=audit.age
    e=audit.event.astype(bool)
    audit['status']=np.select([ended&e,ended&~e,audit.n<4],
                              ['already_repaired','followup_ended','short_history'],'included')
    v=audit.loc[audit.status=='included'].copy()
    v['lag']=(v.age-v['last']).round(6)
    v['U']=(v.Y-v.age).round(6)
    v['Y_star']=v.U.clip(upper=H)
    v['D']=(v.event.astype(bool)&(v.U<=H)).astype(int)
    v['end_minus_readout']=(v.Y-v['last']).round(6)
    assert (v.lag>=0).all() and (v.U>0).all() and (v['last']<v.Y).all()
    np.testing.assert_allclose(v.U+v.lag,v.end_minus_readout)
    return audit,v

def cohort_rows(a,v):
    stats=dict(planned=len(a),eligible=len(v),repaired_by_age=int((a.status=='already_repaired').sum()),
               followup_ended=int((a.status=='followup_ended').sum()),too_short=int((a.status=='short_history').sum()),
               repairs=int(v.event.sum()),repairs_H=int(v.D.sum()),late_repairs=int(v.event.sum()-v.D.sum()),
               censored_before_H=int(((v.event==0)&(v.U<H)).sum()),median_n=v.n.median(),
               lag_median=v.lag.median(),lag_p95=v.lag.quantile(.95),read_at_age=int((v.lag==0).sum()))
    assert stats['planned']==sum(stats[k] for k in ['eligible','repaired_by_age','followup_ended','too_short'])
    return stats

def run(folder):
    folder.mkdir(exist_ok=False,parents=True)
    y,s=split()
    roster={'train':s.train,'val':s.selection_val}
    pool=s.train|s.selection_val
    assert pool.isdisjoint(s.survival_test)
    y=y.loc[sorted(pool)]
    rows=[]
    for chunk in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=['vehicle_id','time_step'],chunksize=80000):
        rows.append(chunk.loc[chunk.vehicle_id.isin(pool)&(chunk.time_step<=max(AGES))])
    x=pd.concat(rows,ignore_index=True)
    s1=np.load(PILOT/'development.npz')
    counts=[]; gaps=[]
    for mode in ['fixed100','scheduled']:
        for part,ids in roster.items():
            ages=planned(ids,mode)
            audit,v=label(ages,x,y)
            if mode=='fixed100':
                np.testing.assert_array_equal(v.index,s1[part+'_id'])
                np.testing.assert_array_equal(v.U,s1[part+'_u'])
                np.testing.assert_array_equal(v.event.astype(bool),s1[part+'_event'])
                np.testing.assert_array_equal(v.n,s1[part+'_timing'][:,1])
                np.testing.assert_allclose(v.lag,s1[part+'_timing'][:,2],atol=1e-6)
            audit[['age','status']].to_csv(folder/f'{mode}_{part}_schedule.csv')
            v.to_csv(folder/f'{mode}_{part}_labels.csv')
            for age in (['all',*AGES] if mode=='scheduled' else [100]):
                a=audit if age=='all' else audit.loc[audit.age==age]
                b=v if age=='all' else v.loc[v.age==age]
                key=dict(mode=mode,split=part,age=age)
                counts.append(dict(**key,**cohort_rows(a,b)))
                for event,mask in [('all_repairs',b.event==1),('within_H',b.D==1)]:
                    for origin,column in [('decision','U'),('last_readout','end_minus_readout')]:
                        z=b.loc[mask,column]
                        gaps.append(dict(**key,repairs=event,origin=origin,n=len(z),minimum=z.min(),
                          p25=z.quantile(.25),median=z.median(),p75=z.quantile(.75),maximum=z.max(),
                          le_1=(z<=1).sum(),le_5=(z<=5).sum(),le_12=(z<=12).sum(),nonpositive=(z<=0).sum()))
    pd.DataFrame(counts).to_csv(folder/'cohorts.csv',index=False,float_format='%.4f')
    pd.DataFrame(gaps).to_csv(folder/'lead_times.csv',index=False,float_format='%.4f')
    print('Fixed S1 IDs, histories, lags and outcomes matched. All admitted inputs precede endpoints.')
    print(pd.DataFrame(counts).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
