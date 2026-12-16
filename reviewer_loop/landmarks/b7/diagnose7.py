"""Descriptive checks of ranking overlap and event-time errors. No model selection."""
import pandas as pd
import numpy as np
from data7 import HERE,KEYS,SEEDS,block,a
from scipy.stats import spearmanr


def inspect(key,seed):
    d = block(key)
    u,e = d['u'],d['event']
    ix,pair = a.matrices(u,e)
    def read(name):
        with np.load(HERE/'predictions'/name/f'run{seed}'/(key+'.npz')) as f:
            np.testing.assert_array_equal(f['id'],d['id'])
            np.testing.assert_array_equal(f['age'],d['age'])
            mu = a.areas(f['S'],a.END)[1]
        return mu,a.credit(-mu,ix,pair)[pair]
    m,c = read('Dual7')
    v,r = read('TimesNet7')
    plus = np.maximum(c-r,0).mean()
    minus = np.maximum(r-c,0).mean()
    common = np.minimum(1-c,1-r).mean()
    np.testing.assert_allclose(plus-minus,c.mean()-r.mean(),atol=1.e-12)
    np.testing.assert_allclose(common+minus,1-c.mean(),atol=1.e-12)
    err1,err2 = m[ix]-u[ix],v[ix]-u[ix]
    delta_rmse = np.sqrt(np.mean(err1**2))-np.sqrt(np.mean(err2**2))
    bias = err1.mean()**2-err2.mean()**2
    variance = err1.var()-err2.var()
    np.testing.assert_allclose(bias+variance,np.mean(err1**2-err2**2))
    denom = np.sqrt(np.mean(err1**2))+np.sqrt(np.mean(err2**2))
    return dict(schedule=key,seed=seed,vehicles=len(u),repairs=len(ix),pairs=len(c),
                rank_rho=spearmanr(m,v).statistic,dual_gain=plus,timesnet_gain=minus,
                common_loss=common,delta_C=plus-minus,mean_mu_diff=(m-v).mean(),
                event_mu_diff=(m[ix]-v[ix]).mean(),event_RMSE_diff=delta_rmse,
                bias_part=bias/denom,spread_part=variance/denom)


def main():
    frame = pd.DataFrame([inspect(key,seed) for key in KEYS for seed in SEEDS])
    scores = pd.read_csv(HERE/'reports/scores.csv')
    def get(arm):
        subset = scores[(scores.arm==arm) & scores.schedule.isin(KEYS)]
        return subset.set_index(['schedule','seed'])[['C_mean120','event_RMSE']]
    diff = get('Dual7')-get('TimesNet7')
    idx = frame.set_index(['schedule','seed'])
    np.testing.assert_allclose(idx.delta_C,diff.loc[idx.index,'C_mean120'],atol=1.e-12)
    np.testing.assert_allclose(idx.event_RMSE_diff,diff.loc[idx.index,'event_RMSE'],atol=1.e-12)
    frame.to_csv(HERE/'reports/diagnostics.csv',index=False)
    print(frame.groupby(frame.schedule=='plan').mean(numeric_only=True).T)


if __name__=='__main__':
    main()
