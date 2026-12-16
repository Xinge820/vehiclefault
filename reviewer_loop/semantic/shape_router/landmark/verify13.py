"""Verify the public B13 summaries without weights or vehicle files."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SEEDS=[42,1,2,3,4,5]
IX=['schedule','band','arm','seed']
COLS=['C_mean120','C120','IBS','event_RMSE']
SHIFTS=['shift1','shift2','shift3']


def load(name):
    return pd.read_csv(ROOT/'reports'/(name+'.csv'))


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)


def survival():
    scores=load('scores')
    assert not scores.duplicated(IX).any() and len(scores)==21*20
    assert set(scores.arm)=={'Parts','Other','Coord','Times9'}
    for arm,t in scores.groupby('arm'):
        assert set(t.seed)==set(SEEDS[:3] if arm=='Other' else SEEDS)
    subset=scores[scores.schedule.isin(SHIFTS)]
    avg=subset.groupby(IX[1:])[COLS].mean()
    same(avg,scores[scores.schedule=='shift_mean'].set_index(IX[1:]).loc[avg.index,COLS])
    assert np.isfinite(scores[COLS]).all().all()
    assert ((scores[COLS[:3]]>=0)&(scores[COLS[:3]]<=1)).all().all()
    points=scores.set_index(IX)
    for name,t in [('means',scores.groupby(IX[:-1])[COLS].mean()),
                   ('sd',scores.groupby(IX[:-1])[COLS].std())]:
        same(t,load(name).set_index(IX[:-1]).loc[t.index,COLS])
    b10=ROOT.parents[2]/'landmarks/b10/reports'
    old=pd.read_csv(b10/'scores.csv')
    old=old[old.arm.isin(['Coord','Times9'])].set_index(IX)
    same(points.loc[old.index,COLS],old[COLS])
    old=pd.read_csv(b10/'verified.csv')
    old=old[old.arm=='Coord'].set_index('seed')
    meta=load('verified').set_index(['arm','seed'])
    assert len(meta)==9 and meta.index.is_unique
    for (arm,i),m in meta.iterrows():
        assert m.shared==old.loc[i,'initial'] and m.params==old.loc[i,'params']+2560
        assert m.common==min(m.epochs,old.loc[i,'epochs']) and 6<=m.epochs<=12
        assert m.initial==meta.loc[('Parts',i),'initial']
        assert m.replay<=1.e-6 and 1<=m.epoch<=m.epochs
        same(m.plan_C120,points.loc[('plan','all',arm,i),'C120'])
    cross=load('cross')
    keys=['schedule','arm','seed']
    assert len(cross)==21*4*9 and not cross.duplicated(keys+['first','other']).any()
    same(cross.C*cross.pairs/cross.groupby(keys).pairs.transform('sum'),cross.contribution)
    base=scores[(scores.band=='all')&(scores.schedule!='shift_mean')].set_index(keys)
    same(cross.groupby(keys).contribution.sum().loc[base.index],base.C_mean120)
    contrasts=load('paired')
    assert len(contrasts)==7*4*2*4
    for r in contrasts.itertuples():
        seeds={'all':SEEDS,'original':SEEDS[:3],'additional':SEEDS[3:]}[r.cohort]
        x=np.array([points.loc[(r.schedule,r.band,r.arm,i),r.metric]-
                    points.loc[(r.schedule,r.band,r.control,i),r.metric] for i in seeds])
        same(x.mean(),r.delta)
        same(x.std(ddof=1),r.sd)
        assert r.wins==(x>0 if r.metric in COLS[:2] else x<0).sum()
        assert len(x)==r.seeds and r.low<=r.high and r.joint_low<=r.joint_high
    p=contrasts.dropna(subset=['sim_low'])
    assert len(p)==4 and (p.schedule=='shift_mean').all() and (p.cohort=='all').all()
    assert set(zip(p.control,p.band))=={(a,b) for a in ['Coord','Times9'] for b in ['all','middle']}
    same(p.sim_low+p.sim_high,2*p.delta)
    assert p.p_family.between(0,1).all()


def morphology():
    info=pd.read_csv(ROOT/'inputs.csv')
    same(info[info['mode']=='parts'][['n','fallback','E0','E1','E2']],
         info[info['mode']=='score'][['n','fallback','E0','E1','E2']])
    roster=info[info['mode']=='parts'].set_index('schedule')
    cm=load('confusion')
    groups=load('groups')
    ref=load('agreement').set_index(['arm','seed','schedule'])
    assert len(ref)==48 and ref.index.is_unique and len(cm)==144
    for key,t in cm.groupby(['arm','seed','schedule']):
        mat=t.sort_values('teacher')[['E0','E1','E2']].to_numpy()
        same(mat.sum(1),roster.loc[key[-1],['E0','E1','E2']].to_numpy(dtype=float))
        r=ref.loc[key]
        same(mat.trace()/mat.sum(),r.accuracy)
        same((mat.diagonal()/mat.sum(1)).mean(),r.macro_recall)
        same((mat.trace()-r.fallback_E0)/(mat.sum()-r.fallback),r.valid_accuracy)
        for w in ['early','grid']:
            g=groups[(groups.arm==key[0])&(groups.seed==key[1])&(groups.schedule==key[2])&(groups.window==w)]
            same(g.sort_values('expert').n,mat.sum(0))
            assert (g.used<=g.n).all()
    details=load('by_seed')
    shape=load('shape')
    for row in shape.itertuples():
        t=details[(details.window==row.window)&(details.outcome==row.outcome)]
        if row.cohort=='original':
            t=t[t.seed.isin([0,*SEEDS[:3]])]
        def mean(arm):
            return 0 if arm=='zero' else t[t.arm==arm].delta.mean()
        same(row.delta,mean(row.arm)-mean(row.control))
        same(row.sim_low+row.sim_high,2*row.delta)
        assert row.sim_low<=row.low<=row.high<=row.sim_high


def replay():
    check=load('replay')
    assert len(check)==36 and not check.duplicated(['arm','seed','schedule']).any()
    assert check.curve_max.max()<=1e-6 and check.rmst_max.max()<=1.2e-4
    matrix=load('expert_matrix')
    assert len(matrix)==81 and (matrix.n>0).all()
    for j in range(3):
        matrix.loc[matrix.expert==j,'own']=matrix['E'+str(j)]
    matrix['gap']=(3*matrix.own-matrix[['E0','E1','E2']].sum(axis=1))/2
    matched=load('matching')
    assert len(matched)==8 and (matched.low<=matched.high).all()
    assert not matched.duplicated(['arm','permutation']).any()
    observed={}
    for key,t in matrix.groupby(['arm','seed','schedule']):
        t=t.sort_values('expert')
        p=t.n.to_numpy()/t.n.sum()
        m=t[['E0','E1','E2']].to_numpy()
        observed[key]=p@m@p-p@np.diag(m)
    for r in matched[matched.permutation=='all'].itertuples():
        def gain(arm):
            return np.array([np.mean([observed[arm,i,k] for k in SHIFTS]) for i in SEEDS[:r.seeds]])
        v=gain('Other' if r.arm=='Other' else 'Parts')
        if r.arm=='Parts_minus_Other':
            v-=gain('Other')
        same(v.mean(),r.gain)
        assert (v>0).sum()==r.wins
    for r in load('experts').itertuples():
        if r.control=='rule':
            continue
        g=matrix[matrix.arm==r.arm]
        if r.expert>=0:
            g=g[g.expert==r.expert]
        x=(g.gap*g.n).groupby([g.seed,g.schedule]).sum()/g.groupby(['seed','schedule']).n.sum()
        same(x.mean(),r.delta)
        assert (x.groupby(level=0).mean()<0).sum()==r.wins


if __name__=='__main__':
    for line in (ROOT/'checks.sha256').read_text().splitlines():
        h,f=line.split()
        content=(ROOT/f).read_bytes()
        # The recorded Scania source includes one CRLF. Prefer the exact bytes.
        assert any(hashlib.sha256(raw).hexdigest()==h
                   for raw in (content,content.replace(b'\r\n',b'\n'))),f
    survival()
    morphology()
    replay()
    print('Verified E12 integration, paired scores, shape contrasts, replay and expert matrices.')
