"""Audit formula B independently and quantify the last-record zero-RUL reference."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE.parents[2]/'semantic/appendix_g/private'
OUT = HERE/'reports'


def check():
    rows = []
    ref = None
    for rec in pd.read_csv(OUT/'scores.csv').itertuples():
        name, seed = rec.model, rec.seed
        path = (REF/f'{name}_{seed}.npz' if name in ('SGS', 'TimesNet') else
                HERE/f'private/{name}/run{seed}/test.npz')
        with np.load(path) as p:
            keep = p['event'] == 1
            y = np.maximum(p['time']-p['last'], 0)[keep].astype(float)
            z = p['rul'][keep].astype(float)
            curve = p['S'][keep].astype(float)
            grid = p['edges']
            b = np.sum(.5*(np.column_stack([np.ones(len(y)), curve[:, :-1]])+curve)*np.diff(grid), axis=1)
            manual = np.maximum(b-p['last'][keep], 0)
        assert len(y) == 341 and y.min() > 0
        if ref is None:
            ref = y
        np.testing.assert_array_equal(y, ref)
        np.testing.assert_allclose(z, manual, atol=.001, rtol=0)
        np.testing.assert_allclose([np.sqrt(np.mean((manual-y)**2)), np.mean(abs(manual-y))],
                                   [rec.RMSE_B, rec.MAE_B], atol=.0001, rtol=0)
        rows.append(dict(model=name, seed=seed, events=len(y), actual_mean=y.mean(),
                         actual_median=np.median(y), zero_RMSE=np.sqrt(np.mean(y**2)),
                         zero_MAE=np.mean(abs(y)), pred_mean=z.mean(), zero_fraction=(z == 0).mean(),
                         bias=np.mean(z-y), formula_max_diff=abs(z-manual).max()))
    pd.DataFrame(rows).to_csv(OUT/'timing.csv', index=False)


if __name__ == '__main__':
    check()
