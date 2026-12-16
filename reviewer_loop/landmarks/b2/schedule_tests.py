from pathlib import Path
import numpy as np
import pandas as pd
from prepare_b2 import draw,HERE
import json

def check_data():
    folder=HERE/'data'
    data=np.load(folder/'development.npz')
    ids=set()
    bounds=json.loads((folder/'bounds.json').read_text())
    for part in ['train','val']:
        roster=pd.read_csv(folder/f'scheduled_{part}_schedule.csv',index_col='vehicle_id')
        labels=pd.read_csv(folder/f'scheduled_{part}_labels.csv',index_col='vehicle_id')
        assert roster.index.is_unique and ids.isdisjoint(roster.index)
        ids.update(roster.index)
        np.testing.assert_array_equal(roster.age,draw(roster.index[::-1],bounds['lo'],bounds['hi']))
        np.testing.assert_array_equal(roster.index[roster.status=='included'],labels.index)
        def get(k):return data[part+'_'+k]
        np.testing.assert_array_equal(get('id'),labels.index)
        np.testing.assert_array_equal(get('age'),labels.age)
        np.testing.assert_array_equal(get('event'),labels.event)
        np.testing.assert_allclose(get('u')+get('age'),labels.Y)
        np.testing.assert_array_equal(get('hit'),get('event')&(get('u')<=120))
        assert (get('u')>0).all()
        m=get('valid')
        x=get('x')
        assert not x[~m].any() and np.isfinite(x).all()
        times=np.expm1(x[:,:,0].astype(float))
        assert (times<=labels.age.to_numpy()[:,None]+1e-4).all()
        np.testing.assert_allclose(times[np.arange(len(m)),m.sum(1)-1],labels['last'],atol=1e-4)
        assert np.all(m.sum(1)>=4)
        print(part,len(labels),'prefix and follow-up verified, width',x.shape[2])
    assert len(ids)==20017
