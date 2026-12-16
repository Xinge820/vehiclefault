"""Rotate the training inspection calendar without inspecting an outcome to set a date."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
B2=ROOT.parent/'b2'
sys.path.insert(0,str(ROOT.parent))
from schedule import DATA,label
from build_inputs import KEY,RAW,SPEC_COLS,make_inputs
SHIFTS=[0,188,376,563]

def rotate(a,j):
    tick=np.rint((a-60)*5).astype(int)
    assert tick.between(0,750).all()
    return ((tick+SHIFTS[j])%751+300)/5

def main():
    target=ROOT/'calendar'
    target.mkdir(exist_ok=False)
    fixed=np.load(B2/'data/development.npz')
    roster=pd.read_csv(B2/'data/scheduled_train_schedule.csv',index_col=KEY).age
    assert roster.index.is_unique and not set(roster.index)&set(fixed['val_id'])
    ages=[rotate(roster,j) for j in range(4)]
    np.testing.assert_allclose(ages[0],roster)
    planned=pd.concat(ages,axis=1)
    planned.columns=[f'age_{j}' for j in range(4)]
    assert (planned.nunique(axis=1)==4).all()
    planned.to_csv(target/'plans.csv')
    y=pd.read_csv(DATA/'train_tte.csv',index_col=KEY).loc[roster.index].rename(
        columns={'length_of_study_time_step':'Y','in_study_repair':'event'})
    parts=[]
    for b in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=RAW,chunksize=60000):
        parts.append(b[b[KEY].isin(roster.index)&(b.time_step<=210)].copy())
    x=pd.concat(parts,ignore_index=True)
    del parts
    specs=pd.read_csv(DATA/'train_specifications.csv',usecols=[KEY,*SPEC_COLS])
    prep=joblib.load(B2/'data/random_preprocessor.joblib')
    covered=set()
    active=set()
    rows=[]
    for j,a in enumerate(ages):
        audit,v=label(a,x[[KEY,'time_step']],y)
        assert (v.age<v.Y).all() and (v['last']<=v.age).all()
        active.update(v.index)
        covered.update(v.index[v.D==1])
        rows.append(dict(calendar=j,shift=SHIFTS[j],n=len(v),hits=int(v.D.sum()),
                         unique_cars=len(active),unique_hits=len(covered)))
        print(rows[-1])
        if j==0:
            for k,val in [('age',v.age),('id',v.index),('u',v.U),('event',v.event)]:
                np.testing.assert_array_equal(fixed['train_'+k],val)
            continue
        data=make_inputs(x.loc[x[KEY].isin(v.index)],specs,v.age,prep)
        np.testing.assert_allclose(data['timing'][:,1:3],v[['n','lag']])
        data.update(u=v.U.to_numpy(),event=v.event.to_numpy(bool))
        np.savez_compressed(target/f'fold{j}.npz',**{'train_'+k:value for k,value in data.items()})
    pd.DataFrame(rows).to_csv(target/'support.csv',index=False)

if __name__=='__main__':
    main()
