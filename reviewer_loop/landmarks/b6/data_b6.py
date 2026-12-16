"""B6 is a sibling of B5. No test data or post-inspection readouts."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
B5 = HERE.parent/'b5'
sys.path.insert(0,str(B5))
from score_grid import SEEDS, KEYS, a

TRAIN = tuple('train'+str(i) for i in range(4))
DATA = HERE.parent/'b2/data/development.npz'


def block(key, inputs=False):
    assert key in TRAIN + KEYS
    split = 'train' if key in TRAIN else 'val'
    if key in ('plan','train0'):
        file = DATA
    elif split == 'train':
        file = HERE.parent/'b3/calendar'/('fold'+key[-1]+'.npz')
    else:
        file = HERE.parent/'b4'/(key+'.npz')
    names = ['id','age','u','event']
    if inputs:
        names += ['x','valid']
    with np.load(file) as f:
        d = {n:f[split+'_'+n] for n in names}
    assert len(set(d['id'])) == len(d['id']) and np.min(d['u']) > 0
    if inputs:
        n = d['valid'].sum(1)
        assert min(n) >= 4 and d['x'].shape[1:] == (32,202)
        np.testing.assert_array_equal(d['valid'],np.arange(32)<n[:,None])
        assert np.isfinite(d['x']).all() and not d['x'][~d['valid']].any()
        assert (np.expm1(d['x'][:,:,0]) <= d['age'][:,None]+.0001).all()
    return d


def check():
    train = set().union(*(block(k)['id'] for k in TRAIN))
    val = set().union(*(block(k)['id'] for k in KEYS))
    assert train.isdisjoint(val)
    h = hashlib.sha256(hashlib.sha256(DATA.read_bytes()).digest())
    for j in range(1,4):
        h.update((HERE.parent/'b3/calendar'/f'fold{j}.npz').read_bytes())
    for seed in SEEDS:
        ref = json.loads((B5/'TimesNet'/f'run{seed}/verified.json').read_text())
        assert ref['seed'] == seed and ref['data_sha256'] == h.hexdigest()
    return h.hexdigest()


def save(arm,seed,key,d,S):
    assert key in KEYS and S.shape == (len(d['id']),10)
    a.areas(S,a.END)
    dest = HERE/'predictions'/arm/f'run{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    name = key+'.npz'
    with np.load(B5/'predictions/TimesNet'/dest.name/name) as p:
        for n in ('age','id'):
            np.testing.assert_array_equal(d[n],p[n])
    if (dest/name).exists():
        with np.load(dest/name) as p:
            np.testing.assert_array_equal(d['id'],p['id'])
            np.testing.assert_array_equal(d['age'],p['age'])
            np.testing.assert_allclose(S,p['S'],rtol=1e-6,atol=1e-6)
    else:
        np.savez(dest/name,id=d['id'],age=d['age'],S=S)
