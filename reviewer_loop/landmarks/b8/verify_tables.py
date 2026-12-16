"""Check public summaries without Scania, GPU, weights or per-vehicle predictions."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE/'reports'
METRICS=['C_mean120','C120','IBS','event_RMSE']
SEEDS=[42,1,2]
CANDIDATES=['Clock','Start']


def verify():
    scores=pd.read_csv(R/'scores.csv')
    fitted=pd.read_csv(R/'verified.csv')
    assert set(fitted.arm)=={'DeepHit','DeepSurv','Dynamic-DeepHit','Dual7','TimesNet7',
                             'TimesStart',*CANDIDATES}
    assert len(fitted)==24 and not fitted.duplicated(['arm','seed']).any()
    assert (fitted.replay<=1e-6).all()
    assert len(scores)==5*len(fitted) and not scores.duplicated(['arm','seed','schedule']).any()
    assert set(scores.schedule)=={'plan','shift1','shift2','shift3','shift_mean'}
    assert set(scores.seed)==set(SEEDS)
    for key,sub in scores[scores.schedule!='shift_mean'].groupby('schedule'):
        assert len(sub)==24 and sub.n.nunique()==1 and sub.repairs.nunique()==1
    def equal(x,y):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
    idx=scores.set_index(['schedule','arm','seed']).sort_index()
    shifted=sum(idx.loc['shift'+str(k),:][METRICS] for k in (1,2,3))/3
    equal(shifted,idx.loc['shift_mean',:][METRICS])
    equal(idx.loc['plan',:].C120,fitted.set_index(['arm','seed']).sort_index().best)
    means=pd.read_csv(R/'means.csv').set_index(['schedule','arm']).sort_index()
    equal(means[METRICS],idx.groupby(['schedule','arm'])[METRICS].mean())
    table=pd.read_csv(R/'matched.csv')
    assert len(table)==16 and not table.duplicated(['schedule','arm','metric']).any()
    for row in table.itertuples():
        assert row.arm in CANDIDATES and row.control=='TimesNet7'
        delta=idx.loc[(row.schedule,row.arm),row.metric]-idx.loc[(row.schedule,row.control),row.metric]
        equal(delta.mean(),row.delta)
        equal(delta.loc[SEEDS],[row.delta_42,row.delta_1,row.delta_2])
        assert 0<=row.p_family<=1 and row.sim_low<=row.delta<=row.sim_high
        assert (row.p_family<.05)==(row.sim_low>0 or row.sim_high<0)
    for arm in CANDIDATES:
        intact=pd.read_csv(HERE/(arm+'_checks.csv')).query('mode=="intact"')
        assert len(intact)==12 and intact.max_curve_change.max()<=1e-6
        ref=idx.xs(arm,level='arm').C_mean120.drop(index='shift_mean',level='schedule')
        equal(intact.set_index(['schedule','seed']).sort_index().C,ref)
    bias=pd.read_csv(R/'bias.csv')
    equal(bias.bias_part+bias.dispersion_part,bias.delta_rmse)
    overlap=pd.read_csv(R/'overlap.csv')
    equal(overlap.shared_change+overlap.composition,overlap.delta_gap)
    print('Verified published B8 scores, matched contrasts, replay, RMSE and pair decompositions.')


if __name__=='__main__':
    verify()
