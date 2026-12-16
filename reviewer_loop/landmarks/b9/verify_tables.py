"""Recalculate aggregate comparisons using only the published CSV files."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE/'reports'
SEEDS = [42,1,2]
METRICS = ['C_mean120','C120','IBS','event_RMSE']
NAMES = {'Dual9','Times9','Dual9Raw','Times9Raw','Start','TimesStart',
         'DeepSurv','DeepHit','Dynamic-DeepHit'}


def equal(x,y):
    if isinstance(x,pd.DataFrame) and isinstance(y,pd.DataFrame):
        pd.testing.assert_index_equal(x.index,y.index)
        pd.testing.assert_index_equal(x.columns,y.columns)
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)


def check_extra(folder,idx,seeds,refs):
    data = pd.read_csv(folder/'scores.csv').set_index(['schedule','arm','seed'],verify_integrity=True).sort_index()
    assert len(data)==5*len(seeds)*4 and set(data.index.get_level_values('seed'))==set(seeds)
    for arm in refs:
        old = idx.xs(arm,level='arm')
        new = data.xs(arm,level='arm')
        equal(old.loc[new.index,METRICS],new[METRICS])
    shifted = sum(data.loc['shift'+str(i),:][METRICS] for i in (1,2,3))/3
    equal(shifted,data.loc['shift_mean',:][METRICS])
    report = pd.read_csv(folder/'matched.csv')
    assert len(report)==8 and set(report.schedule)=={'plan','shift_mean'}
    for r in report.itertuples():
        d = data.loc[(r.schedule,r.arm),r.metric]-data.loc[(r.schedule,r.control),r.metric]
        equal(d.mean(),r.delta)
    replay = folder/'replay.csv'
    if replay.exists():
        table = pd.read_csv(replay)
        assert len(table)==8*len(seeds) and table.max_curve_diff.max()<=1e-6
    print('Verified',folder.name)


def verify():
    scores = pd.read_csv(R/'scores.csv')
    assert set(scores.arm)==NAMES and set(scores.seed)==set(SEEDS)
    assert set(scores.schedule)=={'plan','shift1','shift2','shift3','shift_mean'}
    assert len(scores)==5*3*len(NAMES)
    idx = scores.set_index(['schedule','arm','seed'],verify_integrity=True).sort_index()
    assert idx[METRICS].notna().all().all()
    for key,sub in scores[scores.schedule!='shift_mean'].groupby('schedule'):
        assert sub.n.nunique()==sub.repairs.nunique()==1
    shifted = sum(idx.loc['shift'+str(i),:][METRICS] for i in (1,2,3))/3
    equal(shifted,idx.loc['shift_mean',:][METRICS])
    means = pd.read_csv(R/'means.csv').set_index(['schedule','arm']).sort_index()
    equal(means[METRICS],idx.groupby(['schedule','arm'])[METRICS].mean())
    fitted = pd.read_csv(R/'verified.csv').set_index(['arm','seed'],verify_integrity=True)
    assert len(fitted)==12 and fitted.replay.max()<=1e-6
    equal(fitted.plan_C120,idx.loc['plan',:].loc[fitted.index,'C120'])
    for arm in ['Dual9','Times9']:
        equal(fitted.loc[arm].epoch,fitted.loc[arm+'Raw'].epoch)
    replay = pd.read_csv(HERE/'replay.csv').set_index(['schedule','arm','seed'],verify_integrity=True)
    assert len(replay)==24 and replay.max_curve_diff.max()<=1e-6 and replay.max_RMST_diff.max()<=1.2e-4
    equal(replay.n,idx.loc[replay.index,'n'])
    contrasts = pd.read_csv(R/'paired.csv')
    key = ['schedule','arm','control','metric']
    assert len(contrasts)==5*4*36 and not contrasts.duplicated(key).any()
    for r in contrasts.itertuples():
        delta = idx.loc[(r.schedule,r.arm),r.metric]-idx.loc[(r.schedule,r.control),r.metric]
        equal(delta.mean(),r.delta)
        equal(delta.loc[SEEDS],[r.delta_42,r.delta_1,r.delta_2])
        assert r.wins==int((delta>0 if r.metric in METRICS[:2] else delta<0).sum())
    table = pd.read_csv(R/'matched.csv')
    assert len(table)==8 and set(table.arm)=={'Dual9'} and set(table.control)=={'Times9'}
    assert set(table.schedule)=={'plan','shift_mean'} and not table.duplicated(key).any()
    ref = contrasts.set_index(key).loc[table.set_index(key).index]
    equal(ref[['delta','low','high']],table.set_index(key)[['delta','low','high']])
    assert table.p_family.between(0,1).all()
    assert ((table.sim_low<=table.delta)&(table.sim_high>=table.delta)).all()
    assert ((table.p_family<.05)==((table.sim_low>0)|(table.sim_high<0))).all()
    groups = pd.read_csv(R/'groups.csv')
    for (schedule,_),g in groups.groupby(['schedule','variable']):
        assert len(g)==3
        equal(g.share,g.pairs/g.pairs.sum())
        equal(g.contribution,(g.dual_C-g.times_C)*g.share)
        equal(g.contribution.sum(),means.loc[(schedule,'Dual9'),'C_mean120']-
              means.loc[(schedule,'Times9'),'C_mean120'])
    print('Verified 135 scores, 720 paired comparisons, eight matched intervals and 24 inference checks.')
    for name,seeds in [('screen',[42]),('expanded',SEEDS)]:
        if (HERE/name/'matched.csv').exists():
            check_extra(HERE/name,idx,seeds,['Start','TimesStart'])
    if (HERE/'calibration/matched.csv').exists():
        check_extra(HERE/'calibration',idx,SEEDS,['Dual9','Times9'])
        offsets = pd.read_csv(HERE/'intercepts.csv')
        assert len(offsets)==60 and offsets.replay_max.max()<=1e-6
        assert offsets.groupby(['arm','seed']).events.sum().eq(731).all()


if __name__=='__main__':
    verify()
