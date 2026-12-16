"""Same evaluation setting, B2 training-only preprocessing."""
import joblib
import pandas as pd
import numpy as np
from prepare_b2 import HERE,sm,build_inputs as b

def prepare():
    folder=HERE/'cross'
    folder.mkdir(exist_ok=False)
    ref=np.load(sm.PILOT/'development.npz')
    ages=sm.planned(ref['val_id'],'fixed100')
    parts=[]
    for chunk in pd.read_csv(sm.DATA/'train_operational_readouts.csv',usecols=b.RAW,chunksize=60000):
        parts.append(chunk.loc[chunk.vehicle_id.isin(ages.index)&(chunk.time_step<=100)])
    spec=pd.read_csv(sm.DATA/'train_specifications.csv')
    prep=joblib.load(HERE/'data/random_preprocessor.joblib')
    data=b.make_inputs(pd.concat(parts,ignore_index=True),spec,ages,prep)
    for k in ['id','timing']:
        np.testing.assert_allclose(data[k],ref['val_'+k],atol=1.e-5)
    np.testing.assert_array_equal(data['x'][:,:,:99],ref['val_x'][:,:,:99])
    np.testing.assert_array_equal(data['x'][:,:,-16:-8],ref['val_x'][:,:,-16:-8])
    training=np.load(HERE/'data/development.npz')
    assert set(data['id']).isdisjoint(training['train_id'])
    data['u']=ref['val_u']
    data['event']=ref['val_event']
    np.savez_compressed(folder/'val100.npz',**{'val_'+k:v for k,v in data.items()})
    print('Verified S1 vehicles, readout times, counts, histograms and rolling counters',data['x'].shape)
if __name__=='__main__': prepare()
