"""Public checks of aggregate files. Requires only numpy and pandas."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
IDX=['schedule','band','arm','seed']
METRICS=['C_mean120','C120','IBS','event_RMSE']
SEEDS=[42,1,2,3,4,5]
SHIFTS=['shift1','shift2','shift3']
BANDS=['short','middle','long']


def csv(path):
    return pd.read_csv(ROOT/(path+'.csv'))


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)


def check(stage,arms,comparisons):
    scores=csv(stage+'/scores')
    assert set(scores.arm)==set(arms) and not scores.duplicated(IDX).any()
    assert set(scores.seed)==set(SEEDS) and set(scores.band)==set(['all',*BANDS])
    assert len(scores)==5*4*6*len(arms)
    assert np.isfinite(scores[METRICS]).all().all()
    assert ((scores[METRICS[:3]]>=0)&(scores[METRICS[:3]]<=1)).all().all()
    shifts=scores[scores.schedule.isin(SHIFTS)]
    avg=shifts.groupby(IDX[1:])[METRICS].mean()
    same(avg,scores[scores.schedule=='shift_mean'].set_index(IDX[1:]).loc[avg.index,METRICS])
    frame=scores.set_index(IDX)
    prior=csv('../b10/reports/scores')
    prior=prior[prior.arm.isin(arms)].set_index(IDX)
    same(frame.loc[prior.index,METRICS],prior[METRICS])
    for name,t in [('means',scores.groupby(IDX[:-1])[METRICS].mean()),
                   ('sd',scores.groupby(IDX[:-1])[METRICS].std())]:
        same(csv(stage+'/'+name).set_index(IDX[:-1]).loc[t.index,METRICS],t)
    cross=csv(stage+'/cross')
    idx=['schedule','arm','seed']
    assert not cross.duplicated(idx+['first','other']).any() and len(cross)==4*len(arms)*6*9
    assert (cross.pairs>0).all()
    same(cross.C*cross.pairs/cross.groupby(idx).pairs.transform('sum'),cross.contribution)
    base=scores[(scores.band=='all')&(scores.schedule!='shift_mean')].set_index(idx)
    same(cross.groupby(idx).contribution.sum().loc[base.index],base.C_mean120)
    diagonal=cross[cross['first']==cross.other].rename(columns={'first':'band'}).set_index(IDX)
    same(diagonal.C,frame.loc[diagonal.index,'C_mean120'])
    paired=csv(stage+'/paired')
    assert len(paired)==4*3*10*len(comparisons)
    assert set(zip(paired.arm,paired.control))==set(comparisons)
    assert not paired.duplicated(['cohort','schedule','band','arm','control','metric']).any()
    x=cross[cross['first']=='middle'].set_index(idx+['other'])
    for r in paired.itertuples():
        seeds={'all':SEEDS,'original':SEEDS[:3],'additional':SEEDS[3:]}[r.cohort]
        def lookup(arm,i):
            if r.band in ('middle_short','middle_long'):
                keys=SHIFTS if r.schedule=='shift_mean' else [r.schedule]
                return np.mean([x.loc[(k,arm,i,r.band.split('_')[1]),'C'] for k in keys])
            return frame.loc[(r.schedule,r.band,arm,i),r.metric]
        v=np.array([lookup(r.arm,i)-lookup(r.control,i) for i in seeds])
        same(v.mean(),r.delta)
        same(v.std(ddof=1),r.sd)
        assert (v>0 if r.metric in METRICS[:2] else v<0).sum()==r.wins
        assert r.seeds==len(seeds) and r.low<=r.high and r.joint_low<=r.joint_high
    if stage=='reports':
        p=paired.dropna(subset=['sim_low'])
        assert len(p)==4 and (p.cohort=='all').all() and (p.arm=='Smooth').all()
        assert (p.schedule=='shift_mean').all() and (p.metric==METRICS[0]).all()
        assert set(zip(p.band,p.control))=={(b,a) for b in ['all','middle'] for a in ['Times9','Coord']}
        same(p.sim_low+p.sim_high,2*p.delta)
        assert p.p_family.between(0,1).all()
        meta=csv(stage+'/verified')
        assert len(meta)==6 and set(meta.seed)==set(SEEDS) and meta.max_delta.max()<=1e-6
        assert meta.epochs.between(6,12).all() and (meta.epoch<=meta.epochs).all()
        old=csv('../b10/reports/verified')
        old=old[old.arm=='Coord'].set_index('seed')
        for m in meta.itertuples():
            same(frame.loc[('plan','all','Smooth',m.seed),'C120'],m.plan_C120)
            assert m.initial==old.loc[m.seed,'initial'] and old.loc[m.seed,'params']==m.params
            assert m.common_orders==min(m.epochs,old.loc[m.seed,'epochs'])
    return frame


def main():
    for line in (ROOT/'checks.sha256').read_text().splitlines():
        sha,file=line.split()
        assert hashlib.sha256((ROOT/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==sha
    main_scores=check('reports',['Coord','Times9','Smooth'],
                      [('Smooth','Coord'),('Smooth','Times9'),('Coord','Times9')])
    fixed=check('fixed',['Coord','Smooth','B10On','B12Off'],
                [('B10On','Coord'),('Smooth','B12Off'),('Smooth','B10On'),('B12Off','Coord')])
    check('norm',['Coord','Norm','Stable','Times9'],[('Norm',a) for a in ['Coord','Stable','Times9']])
    idx=main_scores.index.intersection(fixed.index)
    same(main_scores.loc[idx,METRICS],fixed.loc[idx,METRICS])
    family=csv('reports/sensitivity16')
    assert len(family)==16
    ref=csv('reports/paired')
    ref=ref[(ref.cohort=='all')&(ref.schedule=='shift_mean')&(ref.arm=='Smooth')]
    ix=['band','control','metric']
    assert not family.duplicated(ix).any()
    same(family.delta,ref.set_index(ix).loc[family.set_index(ix).index,'delta'])
    for name in ['vehicle','joint']:
        same(family[name+'_lo']+family[name+'_hi'],2*family.delta)
        assert family[name+'_p'].between(0,1).all()
    replay=csv('fixed/replay')
    assert len(replay)==96 and not replay.duplicated(IDX).any()
    assert replay.curve_max.max()<=1.e-6 and replay.rmst_max.max()<=1.2e-4
    assert len(csv('norm/switch'))==24
    for folder in ('reports','norm','before'):
        t=csv(folder+'/level_effect')
        same(t.total,t.level_only+t.remainder)
        same(t[t.other=='middle'].level_only,0.)
    t=csv('reports/retention')
    m=csv('mask')
    assert len(t)==len(m)==36 and set(t.n)==set(m.n)=={5060}
    old=t[t.arm=='Coord'].set_index(['seed','branch'])
    ref=m[m['mode']=='base'].set_index(['seed','branch'])
    same(old.loc[ref.index,'relative'],ref.relative)
    print('Verified B12 matched runs, crossover scores, six-seed contrasts, norm controls and omission tests.')


if __name__=='__main__':
    main()
