"""Give the three B6 comparators the same additional B3 covariates as the B7 pair."""
from unittest.mock import patch
import numpy as np
from data7 import HERE, BASE, SEEDS, old, block
import train_survival as controls


def augmented(key,inputs=True):
    d = block(key,inputs)
    if not inputs:
        return d
    with np.load(BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(f['id'],d['id'])
        np.testing.assert_array_equal(f['age'],d['age'])
        x = d['x']
        d['x'] = np.concatenate([x[:,:,:-16],f['x'],x[:,:,-16:]],axis=-1)
        assert d['x'].shape[1:] == (32,274)
    return d


def run():
    sha = old.check()
    for key in (*old.TRAIN,*old.KEYS):
        with np.load(BASE/(key+'.npz')) as f:
            assert str(f['sha']) == sha
    with patch.object(controls,'HERE',HERE),patch.object(controls,'block',augmented),patch.object(old,'HERE',HERE):
        d,scalers = controls.prepare('cuda')
        for name in controls.MODELS:
            for seed in SEEDS:
                controls.train(name,seed,d,scalers,sha,'cuda')


if __name__=='__main__':
    run()
