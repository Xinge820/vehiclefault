"""One landmark, one row per eligible vehicle. Never construct holdout features."""
from survey import HERE, DATA, split, np, pd
from src.data.preprocess_scania4class import ScaniaTransformerPreprocessor
import joblib

AGE, LENGTH, HORIZON = 100., 32, 120.
def main():
    y,s=split()
    pool = s.train | s.selection_val
    assert pool.isdisjoint(s.survival_test)
    groups = []
    for chunk in pd.read_csv(DATA/'train_operational_readouts.csv',chunksize=60000):
        groups.append(chunk.loc[(chunk.time_step<=AGE)&chunk.vehicle_id.isin(pool)])
    x=pd.concat(groups,ignore_index=True).sort_values(['vehicle_id','time_step'])
    assert x.time_step.max()<=AGE and not x.duplicated(['vehicle_id','time_step']).any()
    counts=x.groupby('vehicle_id').size()
    ids=set(counts[counts>=4].index)&set(y.index[y.Y>AGE])
    specs=pd.read_csv(DATA/'train_specifications.csv')
    prep=ScaniaTransformerPreprocessor(patch_len=4,stride=4,max_patches=LENGTH//4)
    # Fit and construct features on the same observed prefix, before truncating to the recent window.
    train_ids=ids&s.train
    prep.fit(x[x.vehicle_id.isin(train_ids)],specs[specs.vehicle_id.isin(train_ids)])
    joblib.dump(prep,HERE/'preprocessor.joblib')
    out={}
    for group,cohort in [('train',s.train),('val',s.selection_val)]:
        use=sorted(ids & cohort)
        sub=x[x.vehicle_id.isin(use)]
        df,features,_=prep._build_features(sub,specs[specs.vehicle_id.isin(use)])
        assert np.isfinite(features).all()
        arr=np.zeros((len(use),LENGTH,features.shape[1]),dtype=np.float32)
        timing=[]
        for i,(vid,g) in enumerate(df.groupby('vehicle_id')):
            assert use[i]==vid
            hist=g.tail(LENGTH)
            arr[i,:len(hist)]=features[hist.index]
            timing.append([len(hist),len(g),AGE-g.time_step.iloc[-1],g.time_step.iloc[0],g.time_step.diff().mean(),g.time_step.diff().std()])
        frame=y.loc[use]
        u=(frame.Y-AGE).round(6).to_numpy()
        event=frame.event.to_numpy(bool)
        assert (u>0).all()
        time=np.asarray(timing)
        np.testing.assert_allclose(np.expm1(arr[np.arange(len(arr)),time[:,0].astype(int)-1,0]),AGE-time[:,2],atol=1e-4)
        print(group,len(use),'events overall/48/120',event.sum(),event[u<=48].sum(),event[u<=120].sum(),'beyond120',(u>120).sum(),'truncated',(time[:,1]>LENGTH).sum())
        for k,v in dict(id=use,x=arr,timing=time,u=u,event=event).items():
            out[group+'_'+k]=v
    np.savez(HERE/'development.npz',**out)

if __name__=='__main__':
    main()

