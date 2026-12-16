"""Reconstruct the original development schedule using only x and a row mask."""
import numpy as np
from inference import forecast, calibrate, MODELS, ARMS
from data_b6 import HERE, SEEDS, block

if __name__ == '__main__':
    d = block('plan',True)
    for seed in SEEDS:
        for name in (*MODELS,*ARMS):
            if name in MODELS:
                S = forecast(name,seed,d['x'],d['valid'])
                label = name
            else:
                with np.load(HERE/'predictions'/name/f'run{seed}/plan.npz') as f:
                    S = calibrate(name,seed,f['S'])
                label = name+'Cal'
            with np.load(HERE/'predictions'/label/f'run{seed}/plan.npz') as f:
                np.testing.assert_array_equal(f['id'],d['id'])
                np.testing.assert_allclose(f['S'],S,rtol=1e-6,atol=1e-6)
                print(label,seed,'replay',float(abs(f['S']-S).max()))
