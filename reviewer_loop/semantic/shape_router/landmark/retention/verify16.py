"""Audit the B16 aggregate files with NumPy and pandas, offline."""
from pathlib import Path
import sys
import hashlib
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'e12'
sys.path.insert(0,str(OLD))
import verify15
from verify15 import INDEX,SEEDS,KEYS,COLS,same,check_diff


def load(file):
    return pd.read_csv(ROOT/'reports'/(file+'.csv'))


def scores():
    t=load('scores')
    assert len(t)==10*6*5*7 and not t.duplicated(INDEX).any()
    assert np.isfinite(t[COLS]).all().all()
    ix=t.set_index(INDEX)
    m=t.groupby(INDEX[:-1])[COLS].mean()
    same(m,load('means').set_index(INDEX[:-1]).loc[m.index,COLS])
    avg=t[t.schedule.isin(KEYS)].groupby(INDEX[1:])[COLS].mean()
    same(avg,ix.loc['shift_mean'].loc[avg.index,COLS])
    old=verify15.load('scores')
    ref=old[old.arm.isin(['Balanced','Times9','TimeShared'])].set_index(INDEX)
    same(ref[COLS],ix.loc[ref.index,COLS])
    ref=verify15.load('extra_dispatch')
    ref=ref[ref.arm=='Both'].assign(band='all').set_index(INDEX)
    same(ref[COLS],ix.loc[ref.index,COLS])
    pairs=load('paired')
    assert len(pairs)==3*4*4*9*4
    for r in pairs.itertuples():
        seeds={'all':SEEDS,'first':SEEDS[:3],'later':SEEDS[3:]}[r.cohort]
        v=np.array([ix.at[(r.schedule,r.band,'Anchor',i),r.metric]-
                    ix.at[(r.schedule,r.band,r.control,i),r.metric] for i in seeds])
        check_diff(v,r)
    ref=pairs.dropna(subset=['main3_p']).set_index('control')
    assert set(ref.index)=={'Times9','Balanced','Both'} and len(ref)==3
    assert pairs.main6_p.count()==6
    precision=load('precision')
    assert len(precision)==6 and set(precision.draws)=={1000,20000}
    for r in precision.itertuples():
        same(r.delta,ref.loc[r.control].delta)
        same(r.main3_low+r.main3_high,2*r.delta)
        if r.draws==1000:
            for key in ['low','high','main3_low','main3_high','main3_p']:
                same(getattr(r,key),ref.at[r.control,key])
    times=load('times_detail')
    assert len(times)==144
    ra=times[times.arm=='Anchor'].set_index(INDEX)
    same(ra[COLS],ix.loc[ra.index,COLS])
    x=times[times.schedule.isin(KEYS)].groupby(INDEX[1:])[COLS].mean()
    for r in load('times').itertuples():
        a=x.loc[(r.band,'Anchor'),r.metric]
        b=x.loc[(r.band,r.control),r.metric]
        same([a.mean(),b.mean()],[r.model,r.baseline])
        check_diff(a-b,r)


def ranking():
    t=load('rank_detail')
    assert len(t)==4*2*3*6 and not t.duplicated(INDEX).any()
    ref=load('scores').set_index(INDEX)
    rows=t[t.arm.isin(['Anchor','Times9'])].set_index(INDEX)
    same(rows[COLS],ref.loc[rows.index,COLS])
    avg=t.groupby(INDEX[1:])[COLS].mean()
    for r in load('rank').itertuples():
        a=avg.loc[(r.band,r.arm),r.metric]
        b=avg.loc[(r.band,r.control),r.metric]
        same([a.mean(),b.mean()],[r.model,r.baseline])
        check_diff(a-b,r)
    lengths=load('length')
    assert len(lengths)==6*3*9
    for (seed,key),g in lengths.groupby(['seed','schedule']):
        assert g.pairs.sum()==g.total.iloc[0]
        x=ref.at[(key,'E1','Anchor',seed),COLS[0]]
        y=ref.at[(key,'E1','Times9',seed),COLS[0]]
        same(g.net.sum()/g.total.iloc[0],x-y)
        same(g.contribution.sum(),x-y)


def check():
    for p in ROOT.glob('*.sha256'):
        for line in p.read_text().splitlines():
            h,name=line.split()
            assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,name
    assert len(load('pilot'))==63 and len(load('learn'))==90
    p=load('probes')
    assert len(p)==6*7*3*2 and p.rmse.gt(0).all()
    assert not p.duplicated(['seed','layer','expert','target']).any()
    assert p.groupby(['seed','layer','target']).n.sum().eq(55065).all()
    for file in ['breakdown','decomposition']:
        a=load(file)
        same(a.level+a.timing,a.total)
    d=load('dispatch').set_index(['arm','seed','schedule'])
    for r in load('decomposition').itertuples():
        col=f'g{r.expert}_e{r.expert}'
        same(d.at[(r.arm,r.seed,r.schedule),col]-d.at[(r.reference,r.seed,r.schedule),col],r.total)
    with patch.object(verify15,'ROOT',ROOT):
        verify15.groups('',9)
    pd.testing.assert_frame_equal(load('counts'),verify15.load('counts'))
    c=load('crossover_seeds')
    for row in load('crossover').itertuples():
        z=c[c.arm==row.arm]
        assert len(z)==6 and (z.swap>0).sum()==row.positive
        same(z.swap.mean(),row.swap)
    a=load('replay')
    assert len(a)==24 and not a.duplicated(['seed','schedule']).any()
    assert a.route_changes.eq(0).all() and a.curve_max.max()<1e-6 and a.rmst_max.max()<1.2e-4
    assert a.groupby('seed').adapter.nunique().eq(1).all()
    scores()
    ranking()
    print('Verified B16 probes, six-seed predictions, dispatch, paired contrasts, replay and TimesNet controls.')


if __name__=='__main__':check()
