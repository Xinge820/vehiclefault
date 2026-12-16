"""Rebuild the diagnostic's extended channels and predict without labels."""
from unittest.mock import patch
import argparse
import numpy as np
import pandas as pd
import torch
from levels9 import EXTRA,DUAL,TIMES,WIDTH,HERE,b
import predict7
import predict8

original = predict7.channels


def extended(x,extra,valid):
    raw,m = original(x,extra[:,:,:72],valid)
    levels = extra[:,:,72:]
    if levels.shape!=(*valid.shape,97) or not np.isfinite(levels[valid]).all():
        raise ValueError('Expected the 97 training-scaled cumulative levels after the B3 channels.')
    z = torch.as_tensor(levels,dtype=raw.dtype,device=raw.device).masked_fill(~m[...,None],0.)
    return torch.cat([raw[:,:,:-16],z,raw[:,:,-16:]],dim=-1),m


def check(seeds):
    rows = []
    with (patch.multiple(predict7,HERE=HERE,TIMES=TIMES,D=WIDTH,channels=extended),
          patch.multiple(predict8,HERE=HERE,NAMES=[DUAL],channels=extended),
          patch.object(b,'D',WIDTH)):
        for arm,cls in [(DUAL,predict8.Model),(TIMES,predict7.Model)]:
            for seed in seeds:
                model = cls(arm,seed)
                for key in b.KEYS:
                    d = b.block(key,True)
                    with np.load(EXTRA/(key+'.npz')) as f:
                        np.testing.assert_array_equal(d['id'],f['id'])
                        pred = model(d['x'],f['x'],d['valid'])
                    with np.load(HERE/'predictions'/arm/f'run{seed}'/(key+'.npz')) as src:
                        np.testing.assert_array_equal(src['id'],d['id'])
                        np.testing.assert_array_equal(src['age'],d['age'])
                        np.testing.assert_allclose(pred['S'],src['S'],atol=1e-6,rtol=0)
                        if arm==DUAL:
                            np.testing.assert_array_equal(src['router'],pred['route'])
                        rows.append(dict(arm=arm,seed=seed,schedule=key,
                                         max_curve_diff=np.max(np.abs(pred['S']-src['S']))))
                        print(rows[-1],flush=True)
                del model
                torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(HERE/('expanded' if len(seeds)>1 else 'screen')/'replay.csv',index=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--expanded',action='store_true')
    args = p.parse_args()
    check(b.SEEDS if args.expanded else [42])
