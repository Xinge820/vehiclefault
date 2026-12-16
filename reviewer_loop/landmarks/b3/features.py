"""Build only the additional B3 channels from observations available at scheduled age."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
B2=ROOT.parent/'b2'
sys.path.insert(0,str(ROOT.parent))
from schedule import DATA,prefix
from src.data.preprocess_scania4class import HIST_GROUPS,HIST_COLS,COUNTER_COLS

KEY='vehicle_id'
TIME='time_step'
SENSORS=HIST_COLS+COUNTER_COLS

def features(rows,ages):
    x=prefix(rows,ages)
    key=x[KEY]
    t=x[TIME]
    a=key.map(ages)
    g=x.groupby(KEY)
    out={'scheduled':a,'log_lag':np.log1p(a-g[TIME].transform('last'))}
    flags={}
    for name,cols in [*HIST_GROUPS.items(),*((c,[c]) for c in COUNTER_COLS)]:
        # A partial histogram has no known total. Carry both value and timestamp together.
        value=x[cols].sum(axis=1,min_count=len(cols))
        observed=value.notna() & (value>=0)
        level=value.where(observed).groupby(key).ffill()
        stamp=t.where(observed).groupby(key).ffill()
        diff=level.groupby(key).diff()
        dt=stamp.groupby(key).diff()
        rate=diff.clip(lower=0).div(dt.where(dt>0))
        out[name+'_level']=np.log1p(level.fillna(0))
        out[name+'_per_time']=np.log1p((level/stamp.clip(lower=1)).fillna(0))
        out[name+'_rate']=np.log1p(rate.fillna(0))
        flags[name+'_drop']=diff.lt(0)
        flags[name+'_missing']=~observed
    f=pd.DataFrame({**out,**flags},dtype='float32')
    tail=g.tail(32)
    return tail[[KEY,TIME]],f.loc[tail.index].to_numpy(),list(f),len(out)

def validate(x,ages):
    ids=ages.iloc[:128]
    small=x[x[KEY].isin(ids.index)].copy()
    future=small.groupby(KEY).tail(1).copy()
    future[TIME]=future[KEY].map(ids)+.2
    future[SENSORS]=1.e10
    a0,f0,*_=features(small,ids)
    changed=pd.concat([small,future]).sample(frac=1,random_state=42)
    a1,f1,*_=features(changed,ids)
    np.testing.assert_array_equal(a0,a1)
    np.testing.assert_array_equal(f0,f1)
    print('Future extremes and row shuffle unchanged for',len(ids),'cars')
    # No transfer of the last value between vehicles, no spurious drop on missing.
    demo=pd.DataFrame(0.,index=range(5),columns=SENSORS)
    demo[KEY]=[1,1,1,1,2]
    demo[TIME]=[1.,2.,4.,5.,1.]
    demo['171_0']=[6.,np.nan,12.,2.,np.nan]
    _,f,names,_=features(demo,pd.Series([6.,6.],index=[1,2]))
    np.testing.assert_allclose(f[:,names.index('171_0_rate')],np.log1p([0,0,2,0,0]))
    np.testing.assert_allclose(f[:,names.index('171_0_level')],np.log1p([6,6,12,2,0]))
    np.testing.assert_array_equal(f[:,names.index('171_0_drop')],[0,0,0,1,0])

def build():
    data=np.load(B2/'data/development.npz')
    ages={p:pd.Series(data[p+'_age'],index=data[p+'_id']) for p in ['train','val']}
    all_age=pd.concat(list(ages.values()))
    assert all_age.index.is_unique
    chunks=[]
    for block in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=[KEY,TIME,*SENSORS],chunksize=60000):
        chunks.append(block[block[TIME]<=block[KEY].map(all_age)].copy())
    raw=pd.concat(chunks,ignore_index=True)
    del chunks
    print('Visible observations',len(raw))
    validate(raw,ages['val'])
    extra={}
    for p,a in ages.items():
        tail,f,names,k=features(raw[raw[KEY].isin(a.index)],a)
        valid=data[p+'_valid']
        np.testing.assert_array_equal(tail[KEY],np.repeat(a.index.to_numpy(),valid.sum(1)))
        np.testing.assert_allclose(np.expm1(data[p+'_x'][valid,0]),tail[TIME],atol=1e-4)
        assert np.isfinite(f).all()
        if p=='train':
            center=f[:,:k].mean(0,dtype=float)
            sd=np.maximum(f[:,:k].std(0,dtype=float),1e-5)
            scaler=dict(names=names,continuous=k,mean=center.tolist(),scale=sd.tolist())
        f[:,:k]=np.clip((f[:,:k]-center)/sd,-4,4)
        out=np.zeros((*valid.shape,len(names)),dtype='f')
        out[valid]=f
        for key in ['valid','id','age']:
            extra[p+'_'+key]=data[p+'_'+key]
        extra[p+'_extra']=out
        print(p,out.shape,'aligned',int(valid.sum()))
    with (ROOT/'extra.npz').open('xb') as handle:
        np.savez_compressed(handle,**extra)
    (ROOT/'scaler.json').write_text(json.dumps(scaler,indent=2))

if __name__=='__main__':
    build()
