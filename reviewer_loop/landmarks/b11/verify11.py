"""Check all released summaries with numpy and pandas only. No local weights required."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
KEYS=['plan','shift1','shift2','shift3']
SEEDS=[42,1,2,3,4,5]
IDX=['schedule','band','arm','seed']
COLS=['C_mean120','C120','IBS','event_RMSE']


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)


def table(name):
    return pd.read_csv(ROOT/(name+'.csv'))


def group_check(base,arms,bands):
    points=table(base+'/scores')
    assert len(points)==5*len(bands)*len(arms)*6 and not points.duplicated(IDX).any()
    assert set(points.arm)==set(arms) and set(points.band)==set(bands)
    assert set(points.seed)==set(SEEDS) and set(points.schedule)==set(KEYS+['shift_mean'])
    assert np.isfinite(points[COLS]).all().all()
    assert ((points[COLS[:3]]>=0)&(points[COLS[:3]]<=1)).all().all()
    ix=IDX[1:]
    expected=points[points.schedule.isin(KEYS[1:])].groupby(ix)[COLS].mean()
    same(points[points.schedule=='shift_mean'].set_index(ix).loc[expected.index,COLS],expected)
    by=points.groupby(IDX[:-1])[COLS]
    for key,frame in [('means',by.mean()),('sd',by.std())]:
        if base=='fixed' and key=='sd':
            continue
        same(table(base+'/'+key).set_index(IDX[:-1]).loc[frame.index,COLS],frame)
    ref=table('../b10/reports/scores')
    ref=ref[ref.arm.isin(['Coord','Times9'])&ref.band.isin(bands)].set_index(IDX)
    frame=points.set_index(IDX).sort_index()
    same(frame.loc[ref.index,COLS],ref[COLS])
    comp=table(base+'/paired')
    assert len(comp)==4*2*len(COLS)*(3*6 if base=='reports' else 4)
    if base=='reports':
        primary=comp.dropna(subset=['sim_low'])
        assert len(primary)==4 and (primary.arm=='Dual11').all()
        assert (primary.cohort=='all').all() and (primary.band=='all').all()
        assert (primary.metric==COLS[0]).all() and primary.p_family.between(0,1).all()
        assert set(zip(primary.schedule,primary.control))=={(k,c) for k in ('shift1','shift_mean')
                                                           for c in ('Coord','Times11')}
        same(primary.sim_low+primary.sim_high,2*primary.delta)
    for row in comp.itertuples():
        seeds={'all':SEEDS,'original':SEEDS[:3],'additional':SEEDS[3:]}[getattr(row,'cohort','all')]
        def v(arm):
            return np.array([frame.loc[(row.schedule,row.band,arm,i),row.metric] for i in seeds])
        d=(v('Dual11')-v('Times11')-v('Coord')+v('Times9') if row.arm=='gap11'
           else v(row.arm)-v(row.control))
        same(d.mean(),row.delta)
        assert row.low<=row.high
        if base=='reports':
            same(d.std(ddof=1),row.sd)
            assert len(d)==row.seeds and row.joint_low<=row.joint_high
        assert (d>0 if row.metric in COLS[:2] else d<0).sum()==row.wins
    return frame


def diagnostics(base,ours,times,frame):
    for name,band in [('gap','all'),('short','short')]:
        t=table(base+'/'+name).set_index('schedule')
        for k in [*KEYS,'shift_mean']:
            v=np.array([frame.loc[(k,band,ours,i),COLS[0]]-frame.loc[(k,band,times,i),COLS[0]] for i in SEEDS])
            same(t.loc[k,[f'seed_{s}' for s in SEEDS]],v)
            same(t.loc[k,'delta'],v.mean())
        same(t.loc['shift1_minus_23','delta'],t.loc['shift1','delta']-t.loc['shift23','delta'])
        if name=='gap':
            gaps=t.delta
        else:
            small=table(base+'/short_groups')
            for r in small[small.group=='all'].itertuples():
                same(r.delta,t.loc[r.schedule,'delta'])
    for name,axis in [('groups',['schedule','variable']),('joint',['schedule'])]:
        for k,group in table(base+'/'+name).groupby(axis if len(axis)>1 else axis[0]):
            same(group.share.sum(),1.)
            same(group.contribution.sum(),gaps[k[0] if isinstance(k,tuple) else k])
    swaps=table(base+'/swap')
    same(swaps.left+swaps.total,swaps.right)
    same(swaps.first_path+swaps.opponent_path,swaps.total)
    for r in table(base+'/common').itertuples():
        same(r.shared_change+r.composition,gaps[r.right]-gaps[r.left])
        same(r.left_all,(r.left_shared*r.common_pairs+r.left_only*(r.left_pairs-r.common_pairs))/r.left_pairs)
        same(r.right_all,(r.right_shared*r.common_pairs+r.right_only*(r.right_pairs-r.common_pairs))/r.right_pairs)
        if r.right!='plan':
            sub=swaps[(swaps.to==r.right)&(swaps.measure=='gap')]
            full=sub[sub.first_check=='all'].iloc[0]
            part=sub[sub.first_check!='all']
            same(full.total,r.right_shared-r.left_shared)
            same(np.average(part.total,weights=part.pairs),full.total)
    for r in table(base+'/standard').itertuples():
        same(r.mix+r.within,gaps[r.to]-gaps['shift1'])
    follow=table(base+'/follow').set_index('schedule')
    j=table(base+'/joint')
    focal=j[(j.schedule=='shift1')&(j.earlier==1)&(j.medium==1)&(j.late_repair==1)].iloc[0]
    same(focal.gap,follow.loc['shift1','now'])
    same(focal.pairs,follow.loc['shift1','pairs'])
    assert (follow.loc[KEYS[1:],'shared_first']==focal.first_vehicles).all()
    mix=table(base+'/mix')
    assert len(mix)==8 and (mix.draws==500).all()
    assert mix.at_least_as_extreme.between(0,500).all()


def main():
    for line in (ROOT/'checks.sha256').read_text().splitlines():
        digest,path=line.split()
        assert hashlib.sha256((ROOT/path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest
    frame=group_check('reports',['Coord','Times9','Dual11','Times11'],['all','short','middle','long'])
    diagnostics('audit','Coord','Times9',frame)
    diagnostics('after','Dual11','Times11',frame)
    m=table('reports/verified')
    assert len(m)==12 and not m.duplicated(['arm','seed']).any()
    assert m.epochs.between(6,12).all() and (m.epoch<=m.epochs).all()
    assert m.replay.max()<=1e-6 and m.batches_checked.min()>=6
    for r in m.itertuples():
        same(r.plan_C120,frame.loc[('plan','all',r.arm,r.seed),'C120'])
    for arm in ['Dual11','Times11']:
        t=table('reports/replay_'+arm)
        assert len(t)==24 and not t.duplicated(['seed','schedule']).any()
        assert t.curve_max.max()<=1e-6 and t.rmst_max.max()<=1.2e-4
        for r in t.itertuples():
            for band in ['all','short']:
                same(getattr(r,'C_'+band),frame.loc[(r.schedule,band,arm,r.seed),COLS[0]])
    balance=table('balance')
    same(balance.global_gain,2*balance.dL/(balance.dG+balance.dL))
    same(balance.global_gain+balance.local_gain,2.)
    f=table('fixed/replay')
    assert len(f)==48 and f.base_max.max()<=1e-6 and not f.duplicated(['seed','schedule','arm']).any()
    group_check('fixed',['Coord','Times9','Stable','Reverse'],['all','short'])
    print('B11 summaries verified across 6 seeds and 4 schedules, including fixed-weight controls.')


if __name__=='__main__':
    main()
