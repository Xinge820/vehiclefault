"""Rebuild validation channels with hidden future rows, audit all training calendars."""
import numpy as np
import pandas as pd
import json
from features import ROOT,B2,DATA,TIME,KEY,SENSORS,features
from augment import rotate
from schedule import label

def audit():
    d=np.load(B2/'data/development.npz')
    plans=pd.read_csv(ROOT/'calendar/plans.csv',index_col=KEY)
    roster=pd.read_csv(B2/'data/scheduled_train_schedule.csv',index_col=KEY).age
    val=pd.Series(d['val_age'],index=d['val_id'])
    assert set(plans.index)==set(roster.index) and set(plans.index).isdisjoint(val.index)
    raw=[]; times=[]
    for b in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=[KEY,TIME,*SENSORS],chunksize=60000):
        times.append(b.loc[b[KEY].isin(roster.index)&(b[TIME]<=210),[KEY,TIME]])
        raw.append(b[b[KEY].isin(val.index) & (b[TIME]<=b[KEY].map(val))].copy())
    raw=pd.concat(raw,ignore_index=True)
    future=raw.groupby(KEY).tail(1).copy()
    future[TIME]=future[KEY].map(val)+.2
    future[SENSORS]=1e12
    altered=pd.concat([raw,future]).sample(frac=1,random_state=7)
    tab,feats,cols,k=features(altered,val)
    cfg=json.loads((ROOT/'scaler.json').read_text())
    assert k==cfg['continuous'] and cols==cfg['names']
    feats[:,:k]=np.clip((feats[:,:k]-cfg['mean'])/cfg['scale'],-4,4)
    extra=np.load(ROOT/'extra.npz')
    np.testing.assert_array_equal(tab[KEY],np.repeat(val.index.to_numpy(),d['val_valid'].sum(1)))
    np.testing.assert_array_equal(feats,extra['val_extra'][d['val_valid']])
    print('All validation extras identical after adding future extremes and shuffling:',len(val))
    rows=pd.concat(times,ignore_index=True)
    y=pd.read_csv(DATA/'train_tte.csv',index_col=KEY).loc[roster.index].rename(
        columns={'length_of_study_time_step':'Y','in_study_repair':'event'})
    support=pd.read_csv(ROOT/'calendar/support.csv')
    seen=set()
    for j in range(4):
        ages=rotate(roster,j)
        np.testing.assert_array_equal(plans[f'age_{j}'],ages)
        _,v=label(ages,rows,y)
        arr=d if j==0 else np.load(ROOT/'calendar'/f'fold{j}.npz')
        for key,truth in [('id',v.index),('age',v.age),('u',v.U),('event',v.event)]:
            np.testing.assert_array_equal(arr['train_'+key],truth)
        t=np.expm1(arr['train_x'][:,:,0].astype(float))
        mask=arr['train_valid']
        assert not ((t>arr['train_age'][:,None]+.0001)&mask).any()
        np.testing.assert_allclose(t[np.arange(len(v)),mask.sum(1)-1],v['last'],atol=.0001)
        seen.update(v.index[v.D==1])
        assert support.unique_hits.iloc[j]==len(seen)
        print('Training calendar',j,'verified',len(v),'vehicles and',len(seen),'cumulative unique events')
if __name__=='__main__':
    audit()
