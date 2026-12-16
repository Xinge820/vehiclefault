"""Recompute the Setting I tables from the aggregate CSVs only."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'reports'
NAMES = ['DeepSurv', 'DeepHit', 'Dynamic-DeepHit', 'TimesNet', 'SGS']
LABELS = {'SGS': 'SGS-MoE（投稿权重）', 'TimesNet': 'TimesNet（同划分重训）'}
METRICS = ['C-index', 'IBS', 'TD-AUC', 'RMSE_B', 'MAE_B']


def submitted_tables():
    scores = pd.read_csv(OUT/'scores.csv').set_index(['model', 'seed'])
    hist = pd.read_csv(OUT/'selection.csv')
    paired = pd.read_csv(OUT/'paired.csv').set_index('baseline')
    timing = pd.read_csv(OUT/'timing.csv').set_index(['model', 'seed'])
    assert timing.index.equals(scores.index) and (timing.events == 341).all()
    assert timing.formula_max_diff.max() <= .001 and timing.zero_fraction.between(0, 1).all()
    np.testing.assert_allclose(timing.actual_mean, timing.zero_MAE)
    np.testing.assert_allclose(timing.pred_mean-timing.actual_mean, timing.bias)
    assert timing.zero_RMSE.nunique() == timing.zero_MAE.nunique() == 1
    assert scores.index.is_unique and len(scores) == 15 and len(paired) == 3
    seeds = [1, 2, 42]
    assert np.isfinite(scores.values).all() and (scores.IBS > 0).all()
    assert (hist.replay <= 1e-6).all() and hist.groupby(['seed', 'epoch']).order.nunique().max() == 1
    assert len(hist.groupby(['name', 'seed'])) == 9
    for arm in NAMES[:3]:
        for seed in seeds:
            h = hist[(hist.name == arm) & (hist.seed == seed)]
            assert len(h) and h.selected.nunique() == 1
            best = -1.
            for j, r in enumerate(h.itertuples(), 1):
                assert r.epoch == j
                if r.selection_C > best+1e-4:
                    best, chosen = r.selection_C, j
                assert (j-chosen >= 5 or j == 100) == (j == len(h))
            assert h.selected.iloc[0] == chosen
    lines = ['|模型|C-index ↑|IBS ↓|TD-AUC ↑|RUL RMSE ↓|RUL MAE ↓|',
             '|---|---:|---:|---:|---:|---:|']
    for m in NAMES:
        v = scores.loc[m].loc[seeds]
        cols = [f'{v[k].mean():.{p}f} ± {v[k].std(ddof=0):.{p}f}'
                for k, p in zip(METRICS, [5, 5, 5, 2, 2])]
        lines.append('|'+'|'.join([LABELS.get(m, m), *cols])+'|')
    lines += ['', '### 投稿权重相对新增基线的 C-index 差值', '',
              '|对照|差值|领先种子数|车辆配对 95% 区间|Holm 校正 p|',
              '|---|---:|---:|---:|---:|']
    ordered = paired.sort_values('p')
    corrected = np.minimum(1, np.maximum.accumulate(ordered.p.to_numpy()*np.arange(3, 0, -1)))
    np.testing.assert_allclose(corrected, ordered.holm, rtol=0, atol=1e-12)
    for m in NAMES[:3]:
        r = paired.loc[m]
        diff = scores.loc['SGS']['C-index']-scores.loc[m]['C-index']
        assert abs(diff.mean()-r.delta) < 1e-12 and (diff > 0).sum() == r.wins
        assert r.low < r.high and 0 < r.p <= r.holm <= 1
        lines.append(f'|{m}|{r.delta:+.5f}|{int(r.wins)}/3|[{r.low:+.5f}, {r.high:+.5f}]|{r.holm:.5f}|')
    summary = timing.groupby(level=0).mean()
    r = summary.loc['SGS']
    lines += ['', '### 末次记录离维修有多近', '',
              f'341 辆维修车的真实剩余时间均值为 {r.actual_mean:.2f}，中位数为 {r.actual_median:.2f} 个运行时间单位。'
              f'若对每辆车都预测剩余时间为 0，维修车 RMSE 为 {r.zero_RMSE:.2f}，MAE 为 {r.zero_MAE:.2f}，两者均低于投稿模型。'
              '这个事后参照只检查时间误差，不产生生存曲线，也不评价未观察到维修的车辆。', '',
              '|模型|维修车平均预测 RUL|预测为零占比|平均偏差（预测减真实）|',
              '|---|---:|---:|---:|']
    for m in NAMES:
        r = summary.loc[m]
        lines.append(f'|{LABELS.get(m, m)}|{r.pred_mean:.2f}|{r.zero_fraction:.2%}|{r.bias:+.2f}|')
    return '\n'.join(lines)
