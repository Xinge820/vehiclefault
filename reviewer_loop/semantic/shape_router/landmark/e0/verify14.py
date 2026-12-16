"""Public aggregate consistency checks. Does not require local models or data."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SEEDS=[42,1,2,3,4,5]
KEYS=['shift1','shift2','shift3']
COLS=['C_mean120','C120','IBS','event_RMSE']
INDEX=['schedule','band','arm','seed']


def load(name):
    return pd.read_csv(ROOT/'reports'/(name+'.csv'))


def same(x,y):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),atol=1e-10,rtol=0)


def scores():
    a=load('scores')
    assert not a.duplicated(INDEX).any() and len(a)==1260
    assert np.isfinite(a[COLS]).all().all()
    ix=a.set_index(INDEX)
    ref=pd.read_csv(ROOT.parent/'reports/scores.csv')
    ref=ref[ref.arm.isin(['Parts','Times9','Coord'])].set_index(INDEX)
    same(ix.loc[ref.index,COLS],ref[COLS])
    means=a.groupby(INDEX[:-1])[COLS].mean()
    same(means,load('means').set_index(INDEX[:-1]).loc[means.index,COLS])
    shifted=a[a.schedule.isin(KEYS)].groupby(INDEX[1:])[COLS].mean()
    same(shifted,ix.loc['shift_mean'].loc[shifted.index,COLS])
    paired=load('paired')
    assert len(paired)==576
    for row in paired.itertuples():
        seeds={'all':SEEDS,'first':SEEDS[:3],'later':SEEDS[3:]}[row.cohort]
        diff=np.array([ix.at[(row.schedule,row.band,'Balanced',i),row.metric]-
                       ix.at[(row.schedule,row.band,row.control,i),row.metric] for i in seeds])
        same(diff.mean(),row.delta)
        same(diff.std(ddof=1),row.sd)
        assert row.wins==(diff>0 if row.metric in COLS[:2] else diff<0).sum()
        assert row.low<=row.high and row.joint_low<=row.joint_high
    main=paired.dropna(subset=['sim_low']).set_index(['band','control'])
    assert len(main)==6 and (main.metric=='C_mean120').all()
    precision=load('precision')
    assert set(precision.draws)=={1000,20000} and len(precision)==12
    for n,t in precision.groupby('draws'):
        x=t.set_index(['band','control']).loc[main.index]
        same(x.delta,main.delta)
        same(x.sim_low+x.sim_high,2*x.delta)
        if n==1000:
            for j in ['low','high','sim_low','sim_high','p_family']:same(x[j],main[j])
    ts=load('times_detail')
    assert len(ts)==96
    sel=ts[ts.arm=='Balanced'].set_index(INDEX)
    same(sel[COLS],ix.loc[sel.index,COLS])
    ts=ts[ts.schedule.isin(KEYS)].groupby(INDEX[1:])[COLS].mean()
    for row in load('times').itertuples():
        x=ts.loc[(row.band,'Balanced'),row.metric].to_numpy()
        y=ts.loc[(row.band,'TimesAux'),row.metric].to_numpy()
        same([x.mean(),y.mean(),(x-y).mean()],[row.model,row.baseline,row.delta])


def groups():
    d=load('diagnosis')
    same(d.gap,d.failure+d.survived)
    assert (d.n>0).all()
    g=d[d.subset=='all'].set_index(['arm','schedule','seed','scope'])
    m=load('matrix')
    assert len(m)==891
    for r in m.itertuples():
        z=g.loc[(r.arm,r.schedule,r.seed,'E'+str(r.expert))]
        v=[r.E0,r.E1,r.E2]
        same([r.n,v[r.expert],1.5*(v[r.expert]-np.mean(v))],[z.n,z.nll,z.gap])
    counts=m[m.arm=='Parts'].set_index(['schedule','seed','expert']).n
    for arm,t in m.groupby('arm'):
        v=t.set_index(['schedule','seed','expert']).n
        same(v,counts.loc[v.index])
    effects=load('effects')
    assert (effects.low<=effects.high).all()
    z=effects[effects.control=='zero'].set_index(['arm','scope','metric'])
    for row in effects.itertuples():
        if row.control!='zero':
            same(row.delta,z.at[(row.arm,row.scope,row.metric),'delta']-z.at[(row.control,row.scope,row.metric),'delta'])
        elif row.metric in ['nll','gap','failure','survived','risk_gap']:
            vals=[g.at[(row.arm,k,i,row.scope),row.metric] for k in KEYS for i in SEEDS]
            same(row.delta,np.mean(vals))
    detail=load('exchange_detail')
    assert len(detail)==4*6*3
    for j,l in [(0,1),(0,2),(1,2)]:
        same(detail[f'swap_{j}{l}'],.5*(detail[f'g{j}_e{l}']+detail[f'g{l}_e{j}']-
                                      detail[f'g{j}_e{j}']-detail[f'g{l}_e{l}']))
    same(detail.swap_avg,detail[['swap_01','swap_02','swap_12']].mean(axis=1))
    for row in load('exchange').itertuples():
        t=detail[detail.arm==row.arm]
        same(row.estimate,t[row.metric].mean())
        if row.arm in ['Parts','Balanced'] and row.metric=='matching':
            same(row.estimate,z.at[(row.arm,'all','matching'),'delta'])


def verify():
    for name in ['base','selection','moment','transfer','contrast']:
        for line in (ROOT/(name+'.sha256')).read_text().splitlines():
            h,p=line.split()
            assert hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,p
    folds=pd.read_csv(ROOT/'folds.csv')
    assert folds.vehicles.sum()==16431 and folds.rows.sum()==55065
    a=load('replay')
    assert len(a)==24 and not a.duplicated(['seed','schedule']).any()
    assert (a.route_changes==0).all() and a.curve_max.max()<1e-6 and a.rmst_max.max()<1.2e-4
    assert a.groupby('seed').adapter.nunique().eq(1).all()
    scores()
    groups()
    print('Verified B14 fits, group decomposition, exchanges, matched scores, and replay summaries.')


if __name__=='__main__':verify()
