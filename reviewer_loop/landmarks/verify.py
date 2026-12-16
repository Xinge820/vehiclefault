"""Verify saved arrays, role separation, and lead-time identities after serialization."""
import re
from schedule import HERE, H, planned
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def verify(folder):
    ids=set()
    data=np.load(folder/'random_development.npz')
    for part in ('train','val'):
        def fetch(field): return data[part+'_'+field]
        reg=pd.read_csv(folder/f'scheduled_{part}_schedule.csv',index_col='vehicle_id')
        labels=pd.read_csv(folder/f'scheduled_{part}_labels.csv',index_col='vehicle_id')
        assert reg.index.is_unique and not ids.intersection(reg.index)
        ids.update(reg.index)
        np.testing.assert_array_equal(reg.age,planned(reg.index,'scheduled'))
        np.testing.assert_array_equal(reg.index[reg.status=='included'],labels.index)
        np.testing.assert_array_equal(fetch('id'),labels.index)
        for key,col in [('age','age'),('event','event'),('u','U'),('observed','Y_star'),('hit','D')]:
            np.testing.assert_array_equal(fetch(key),labels[col])
        v=fetch('valid')
        x=fetch('x')
        assert v.shape==x.shape[:2] and np.isfinite(x).all() and not x[~v].any()
        last=np.expm1(x[:,:,0].astype(float))
        np.testing.assert_allclose(last[np.arange(len(v)),v.sum(1)-1],labels['last'],atol=1e-4)
        assert (last[v]<=np.broadcast_to(fetch('age')[:,None],v.shape)[v]+1e-4).all()
        np.testing.assert_array_equal(fetch('hit'),fetch('event') & (fetch('u')<=H))
        np.testing.assert_allclose(fetch('u')+fetch('age'),labels.Y)
        assert (labels.Y>labels.age).all()
        print(part,len(labels),'verified. Maximum usable length',v.sum(1).max())
    assert len(ids)==20017
    print('Verified disjoint development groups, masks, time order and outcome identities.')

if __name__=='__main__': verify(Path(sys.argv[1]))
