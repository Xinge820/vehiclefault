"""Construct development-only supplementary inputs, separate from S1 artifacts."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from schedule import DATA,planned,prefix,H,split
from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor, HIST_COLS, COUNTER_COLS, SPEC_COLS

KEY='vehicle_id'
RAW=[KEY,'time_step',*HIST_COLS,*COUNTER_COLS]
LENGTH=32

def make_inputs(rows,specs,ages,prep):
    # Restrict columns and history before any rolling statistic or missing-value fill.
    x=prefix(rows[RAW],ages)
    ids=ages.index.to_numpy()
    if not ages.index.is_unique or not ages.index.is_monotonic_increasing:
        raise ValueError('Supply distinct IDs in increasing order.')
    spec=specs.loc[specs[KEY].isin(ids),[KEY,*SPEC_COLS]]
    if not spec[KEY].is_unique or len(spec)!=len(ids): raise ValueError('Missing or repeated specifications')
    counts=x.groupby(KEY).size().reindex(ids,fill_value=0)
    if (counts<4).any(): raise ValueError('Not enough visible history')
    df,feat,_=prep._build_features(x,spec)
    if not np.isfinite(feat).all(): raise ValueError('Nonfinite features')
    n=counts.to_numpy()
    valid=np.arange(LENGTH)<np.minimum(n,LENGTH)[:,None]
    latest=df.groupby(KEY).tail(LENGTH)
    inputs=np.zeros((*valid.shape,feat.shape[1]),dtype='f')
    inputs[valid]=feat[latest.index]
    last=df.groupby(KEY).time_step.last().reindex(ids)
    lag=(ages-last).round(6)
    gaps=df.groupby(KEY).time_step.diff().groupby(df[KEY])
    timing=np.column_stack([valid.sum(1),n,lag,df.groupby(KEY).time_step.first(),gaps.mean(),gaps.std()])
    seen=np.expm1(inputs[np.arange(len(n)),valid.sum(1)-1,0])
    np.testing.assert_allclose(seen,last,atol=1e-4)
    if (lag<0).any(): raise AssertionError('Lookahead')
    return dict(id=ids,age=ages.to_numpy(),x=inputs,valid=valid,timing=timing)

def build(folder):
    _,split_ids=split()
    labels={}
    for part,allowed in [('train',split_ids.train),('val',split_ids.selection_val)]:
        frame=pd.read_csv(folder/f'scheduled_{part}_labels.csv',index_col=KEY)
        assert set(frame.index)<=allowed and frame.index.is_unique
        np.testing.assert_array_equal(frame.age,planned(frame.index,'scheduled'))
        labels[part]=frame
    ages=pd.concat([frame.age for frame in labels.values()])
    assert ages.index.is_unique
    chunks=[]
    for chunk in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=RAW,chunksize=60000):
        a=chunk[KEY].map(ages)
        chunks.append(chunk[chunk.time_step<=a].copy())
    x=pd.concat(chunks,ignore_index=True)
    del chunks
    specs=pd.read_csv(DATA/'train_specifications.csv',usecols=[KEY,*SPEC_COLS])
    train=labels['train'].index
    prep=ScaniaTransformerPreprocessor(patch_len=4,stride=4,max_patches=LENGTH//4)
    prep.fit(x[x[KEY].isin(train)],specs[specs[KEY].isin(train)])
    out={}
    for part,frame in labels.items():
        sub=x[x[KEY].isin(frame.index)]
        data=make_inputs(sub,specs,frame.age,prep)
        np.testing.assert_allclose(data['timing'][:,1:3],frame[['n','lag']])
        np.testing.assert_allclose(frame.U,frame.Y-frame.age)
        np.testing.assert_array_equal(frame.D,(frame.U<=H)&frame.event.astype(bool))
        data.update(u=frame.U.to_numpy(),event=frame.event.to_numpy(bool),
                    observed=frame.Y_star.to_numpy(),hit=frame.D.to_numpy(bool))
        out.update({part+'_'+k:v for k,v in data.items()})
        print(part,data['x'].shape,'events in horizon',int(data['hit'].sum()))
        if part=='val':
            # No new input when hidden rows with extreme values are appended.
            sample=frame.groupby('age').head(32)
            base=sub[sub[KEY].isin(sample.index)]
            future=base.groupby(KEY).tail(1).copy()
            future['time_step']=future[KEY].map(sample.age)+1
            future[HIST_COLS+COUNTER_COLS]=1e8
            altered=pd.concat([base,future]).sample(frac=1,random_state=42)
            check=make_inputs(altered,specs,sample.age,prep)
            for k,value in check.items():
                np.testing.assert_array_equal(value,data[k][frame.index.get_indexer(sample.index)])
            print('Future-row invariance and order invariance passed on',len(sample),'real histories')
    with (folder/'random_development.npz').open('xb') as f:
        np.savez_compressed(f,**out)
    with (folder/'random_preprocessor.joblib').open('xb') as f:
        joblib.dump(prep,f)
    print('Development-only supplementary dataset saved.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    build(p.parse_args().folder)
