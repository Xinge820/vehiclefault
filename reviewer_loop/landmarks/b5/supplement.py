"""Descriptive secondary metrics and an independent check of the main score table."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, cumulative_dynamic_auc
from sksurv.nonparametric import kaplan_meier_estimator
from scipy.integrate import trapezoid
from score_grid import HERE, KEYS, get, a


def supplemental(folder):
    scores = pd.read_csv(folder / 'scores.csv')
    with np.load(HERE.parent / 'b2/data/development.npz') as d:
        train = a.Surv.from_arrays(d['train_event'], d['train_u'])
    rows = []
    for schedule in KEYS:
        d = get(schedule)
        u = d['u']
        hits = a.event_mask(u,d['event'])
        val = a.Surv.from_arrays(hits, np.minimum(u, 121.))
        times, survival = kaplan_meier_estimator(d['event'], u)
        km120 = 1 - np.r_[1., survival][np.searchsorted(times, 120., side='right')]
        for row in scores.loc[scores.schedule == schedule].itertuples():
            f = HERE / 'predictions' / row.arm / f'run{row.seed}' / (schedule + '.npz')
            with np.load(f) as p:
                np.testing.assert_array_equal(p['id'], d['id'])
                np.testing.assert_array_equal(p['age'], d['age'])
                S = p['S']
            auc, _ = cumulative_dynamic_auc(train, val, 1-S[:, [3, 9]], a.END[[3, 9]])
            _, bs = brier_score(train, val, S, a.END)
            np.testing.assert_allclose(trapezoid(bs, a.END)/108, row.IBS)
            mu = a.restricted_mean(S)
            # Algebraic cross-check only. Never select a decoder by model.
            midpoint = (-np.diff(np.c_[np.ones(len(S)), S], axis=1)) @ (a.END-6.) + 120*S[:, -1]
            np.testing.assert_allclose(mu,midpoint,atol=1e-10,rtol=0)
            err = mu[hits] - u[hits]
            np.testing.assert_allclose(np.sqrt(np.mean(err**2)), row.event_RMSE)
            rows.append(dict(schedule=schedule, arm=row.arm, seed=row.seed, AUC48=auc[0],
                             AUC120=auc[1], Brier120=bs[-1], event_MAE=np.abs(err).mean(),
                             event_bias=err.mean(), KM120=km120, risk_minus_KM=row.risk-km120))
    result = pd.DataFrame(rows)
    extra = result[result.schedule != 'plan'].groupby(['arm','seed'], as_index=False).mean(numeric_only=True)
    extra['schedule'] = 'shift_mean'
    result = pd.concat([result, extra], ignore_index=True)
    result.to_csv(folder/'secondary.csv', index=False)
    print(result.groupby(['schedule','arm']).mean(numeric_only=True).drop(columns=['seed']).round(5))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('reports', type=Path, nargs='?', default=HERE/'reports')
    supplemental(p.parse_args().reports)
