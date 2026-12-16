"""Validate released aggregates and produce the Markdown tables, without checkpoints."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from submitted.tables import submitted_tables

HERE = Path(__file__).resolve().parent
OUT = HERE/'reports'
SEEDS = [42, 1, 2, 3, 4, 5]
NAMES = ['DeepSurv', 'DeepHit', 'Dynamic-DeepHit', 'Times9', 'Coord', 'Anchor']
DISPLAY = {'Times9': 'TimesNet', 'Coord': 'SGS-MoE B10', 'Anchor': 'SGS-MoE B16（附列）'}
COLS = ['C_mean120', 'C120', 'IBS', 'event_RMSE']
KEYS = ['shift1', 'shift2', 'shift3']
BEGIN, END = '<!-- begin results -->', '<!-- end results -->'


def landmark_tables():
    scores = pd.read_csv(OUT/'scores.csv').set_index(['arm', 'seed', 'schedule'])
    hist = pd.read_csv(OUT/'history.csv')
    paired = pd.read_csv(OUT/'paired.csv').set_index(['control', 'metric'])
    assert scores.index.is_unique and len(scores) == 6*6*5
    assert paired.index.is_unique and len(paired) == 12
    assert np.isfinite(scores[COLS]).all().all()
    assert hist.sha.nunique() == 1 and hist.replay_max.max() <= 1e-6
    assert len(hist.groupby(['arm', 'seed'])) == 18
    for (arm, seed), h in hist.groupby(['arm', 'seed']):
        assert arm in NAMES[:3] and seed in SEEDS and 6 <= len(h) <= 12
        assert list(h.epoch) == list(range(1, len(h)+1))
        assert h.selected.sum() == 1 and h.loc[h.plan_C120.idxmax(), 'selected'] == 1
        assert abs(h.plan_C120.max()-scores.at[(arm, seed, 'plan'), 'C120']) < 1e-12
        assert h.steps.is_monotonic_increasing
        for j in range(6, len(h)+1):
            stop = j == 12 or j-(1+np.argmax(h.plan_C120.values[:j])) >= 3
            assert stop == (j == len(h))
    blocks = {}
    for arm in NAMES:
        block = scores.xs(arm, level='arm')
        vals = block.xs('shift_mean', level='schedule').loc[SEEDS, COLS]
        checks = [block.xs(k, level='schedule').loc[SEEDS, COLS] for k in KEYS]
        np.testing.assert_allclose(vals, np.mean(checks, axis=0), atol=1e-12, rtol=0)
        blocks[arm] = vals
    lines = [BEGIN, '|模型|主 C ↑|C120 ↑|IBS ↓|窗内维修 RMSE ↓|',
             '|---|---:|---:|---:|---:|']
    for arm, v in blocks.items():
        cells = [f'{v[c].mean():.{p}f} ± {v[c].std():.{p}f}' for c, p in zip(COLS, [5, 5, 6, 2])]
        lines.append('|'+'|'.join([DISPLAY.get(arm, arm), *cells])+'|')
    lines += ['', '### B10 与三种新增基线的配对比较', '',
              '|对照|主 C 差值|领先种子数|三项同时 95% 区间|校正后 p|',
              '|---|---:|---:|---:|---:|']
    for name in NAMES[:3]:
        diff = blocks['Coord']-blocks[name]
        for j, c in enumerate(COLS):
            r = paired.loc[(name, c)]
            assert abs(diff[c].mean()-r.delta) < 1e-12
            assert (diff[c] > 0 if j < 2 else diff[c] < 0).sum() == r.wins
        r = paired.loc[(name, COLS[0])]
        assert r.sim_low < r.delta < r.sim_high and 0 < r.p_family <= 1
        lines.append(f'|{name}|{r.delta:+.5f}|{int(r.wins)}/6|[{r.sim_low:+.5f}, {r.sim_high:+.5f}]|{r.p_family:.3f}|')
    lines += ['', '### 各种子的主 C', '', '|模型|42|1|2|3|4|5|', '|---|---:|---:|---:|---:|---:|---:|']
    for arm, v in blocks.items():
        lines.append('|'+'|'.join([DISPLAY.get(arm, arm), *[f'{n:.5f}' for n in v[COLS[0]]]])+'|')
    return lines


def tables():
    lines = landmark_tables()
    fixed = pd.read_csv(OUT/'fixed.csv').set_index(['arm', 'seed'])
    assert fixed.index.is_unique and len(fixed) == 15
    lines += ['', '## 固定年龄 100 的 S1 对照', '',
              '此表沿用 S1 的三个种子和未校准预测。选轮和评价共用 3,455 辆开发车，其中 186 辆在窗内维修。各列为种子均值。', '',
              '|模型|C120 ↑|主 C ↑|IBS ↓|窗内维修 RMSE ↓|', '|---|---:|---:|---:|---:|']
    for arm in [*NAMES[:4], 'on']:
        tag = 'TimesNet' if arm == 'Times9' else arm
        v = fixed.xs(tag, level='arm').loc[SEEDS[:3]]
        assert np.isfinite(v[COLS]).all().all()
        assert ((v.epoch >= 1) & (v.epoch <= v.epochs) & v.epochs.between(6, 12)).all()
        if tag in NAMES[:3]:
            assert (v.replay_max <= 1e-6).all()
        label = 'SGS-MoE S1' if tag == 'on' else tag
        r = v.mean()
        lines.append(f'|{label}|{r.C120:.5f}|{r.C_mean120:.5f}|{r.IBS:.6f}|{r.event_RMSE:.2f}|')
    return '\n'.join([*lines, END])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--update', action='store_true', help='Regenerate only the tables in README.md')
    args = parser.parse_args()
    path = HERE/'README.md'
    text = path.read_text(encoding='utf-8')
    assert text.count(BEGIN) == text.count(END) == 1
    result = tables()
    rebuilt = text[:text.index(BEGIN)] + result + text[text.index(END)+len(END):]
    start, end = '<!-- ASOC start -->', '<!-- ASOC end -->'
    assert rebuilt.count(start) == rebuilt.count(end) == 1
    rebuilt = (rebuilt[:rebuilt.index(start)+len(start)]+'\n'+submitted_tables()+'\n'
               +rebuilt[rebuilt.index(end):])
    if args.update:
        path.write_text(rebuilt, encoding='utf-8')
    else:
        assert rebuilt == text, 'Stale result tables'
    print('Verified 36 runs across three protocols, 210 score rows, 15 primary and 3 historical paired differences.')
