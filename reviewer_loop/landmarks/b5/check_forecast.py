"""End-to-end B5 prediction checks against each saved development curve."""
from predict_grid import Forecaster, b, folder, np
from rotate_center import SEEDS, HERE

def check():
    with np.load(HERE.parent / 'b2/data/development.npz') as f:
        x, valid = f['val_x'], f['val_valid']
    net = b.model(202, 10)
    for arm in ('B3', 'Combined', 'Phase'):
        for seed in SEEDS:
            results = Forecaster(arm, seed, net)(x, valid)
            with np.load(folder(arm, seed) / 'val.npz') as ref:
                np.testing.assert_allclose(ref['S'], results['S'], rtol=1e-6, atol=1e-6)
                np.testing.assert_array_equal(ref['router'], results['route'])
                np.testing.assert_allclose(1-ref['S'][:, -1], results['risk120'], atol=1e-6)
                expected = np.trapz(np.c_[np.ones(len(x)), ref['S']], dx=12, axis=1)
                np.testing.assert_allclose(expected, results['rmst120'], atol=1e-5)
            print('PASS forecast', arm, seed, len(x), flush=True)

if __name__ == '__main__':
    check()
