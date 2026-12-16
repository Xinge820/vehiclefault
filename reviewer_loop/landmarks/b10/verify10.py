"""Aggregate verification without raw records, predictions, GPUs or checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE/'reports'
COLS = ['C_mean120','C120','IBS','event_RMSE']
SEEDS = [42,1,2,3,4,5]
ARMS = ['Dual9','Times9','Coord']
KEYS = ['plan','shift1','shift2','shift3']


def eq(x,y):
    if hasattr(x,'index') and hasattr(y,'index') and isinstance(x,(pd.Series,pd.DataFrame)):
        pd.testing.assert_index_equal(x.index,y.index)
    np.testing.assert_allclose(x,y,rtol=0,atol=1.e-10)


def verify():
    scores = pd.read_csv(R/'scores.csv')
    assert len(scores)==5*4*3*6 and set(scores.seed)==set(SEEDS) and set(scores.arm)==set(ARMS)
    assert set(scores.schedule)==set(KEYS+['shift_mean'])
    assert set(scores.band)=={'short','middle','long','all'}
    ix = ['schedule','band','arm','seed']
    table = scores.set_index(ix,verify_integrity=True).sort_index()
    assert np.isfinite(table[COLS].values).all()
    mean = table.groupby(ix[:-1])[COLS]
    eq(mean.mean(),pd.read_csv(R/'means.csv').set_index(ix[:-1]).sort_index()[COLS])
    eq(mean.std(),pd.read_csv(R/'sd.csv').set_index(ix[:-1]).sort_index()[COLS])
    m = table.loc['shift_mean',:][COLS]
    eq(m,sum(table.loc[k,:][COLS] for k in KEYS[1:])/3)
    counts = pd.read_csv(R/'counts.csv').set_index(['schedule','band'],verify_integrity=True)
    for r in pd.read_csv(R/'vehicles.csv').itertuples():
        assert r.unique==r.one+r.two+r.three and r.rows==r.one+2*r.two+3*r.three
        col = 'repairs' if r.kind=='repaired' else 'n'
        assert r.rows==sum(counts.loc[(k,r.band),col] for k in KEYS[1:])
    for k in KEYS:
        frame = counts.loc[k,:]
        for col in ('n','partial','repairs','first_pairs','age_le110'):
            assert frame.loc['all',col]==frame.drop(index='all')[col].sum()
    links = pd.read_csv(R/'first_repair.csv')
    assert len(links)==4*3*6*3
    for row in links.itertuples():
        ct = counts.loc[(row.schedule,row.band),:]
        within = table.loc[(row.schedule,row.band,row.arm,row.seed),'C_mean120']
        eq(row.first_C*ct.first_pairs,within*ct.pairs+row.other_length_C*(ct.first_pairs-ct.pairs))
    by = links.groupby(['schedule','arm','seed']).contribution.sum()
    eq(by,table.xs('all',level='band').loc[by.index,'C_mean120'])
    partial = pd.read_csv(R/'partial.csv')
    comp = partial.groupby(['schedule','arm','seed']).contribution.sum()
    eq(comp,table.xs('short',level='band').loc[comp.index,'C_mean120'])
    meta = pd.read_csv(R/'verified.csv').set_index(['arm','seed'],verify_integrity=True).sort_index()
    eq(meta.plan_C120,table.loc[('plan','all'),'C120'])
    assert (meta.replay<=1.e-6).all() and (meta.batches_checked>=6).all()
    eq(meta.loc['Coord'].params,meta.loc['Dual9'].params)
    for seed in SEEDS[3:]:
        assert meta.loc[('Dual9',seed),'initial']==meta.loc[('Coord',seed),'initial']
    paired = pd.read_csv(R/'paired.csv')
    assert len(paired)==3*2*3*4
    for row in paired.itertuples():
        seeds = dict(all=SEEDS,original=SEEDS[:3],additional=SEEDS[3:])[row.cohort]
        diff = (m.loc[(row.band,row.arm),row.metric]-m.loc[(row.band,row.control),row.metric]).loc[seeds]
        eq(diff.mean(),row.delta)
        eq(diff.std(),row.sd)
        assert row.seeds==len(diff)
        assert row.wins==int((diff>0 if row.metric in COLS[:2] else diff<0).sum())
    primary = paired.dropna(subset=['p_family'])
    assert len(primary)==4 and set(primary.arm)=={'Coord'} and set(primary.metric)=={'C_mean120'}
    assert primary.p_family.between(0,1).all()
    raw = pd.read_csv(HERE.parent/'b9/reports/scores.csv').set_index(['schedule','arm','seed'])
    old = scores[(scores.band=='all')&scores.arm.isin(ARMS[:2])&scores.seed.isin(SEEDS[:3])]
    old = old.set_index(['schedule','arm','seed'])
    eq(old[COLS],raw.loc[old.index,COLS])
    print('Verified 360 scores, 72 contrasts, counts, comparator groups and matched starts.')


def replay():
    root = HERE/'replay'
    compare = pd.read_csv(root/'interaction.csv')
    assert len(compare)==24
    for arm in ARMS:
        r = pd.read_csv(root/(arm+'.csv')).set_index(['seed','schedule'],verify_integrity=True)
        assert len(r)==24 and r.curve_max.max()<=1e-6 and r.rmst_max.max()<=1.2e-4
        if arm=='Times9':
            continue
        d = pd.read_csv(root/(arm+'_modes.csv'))
        assert len(d)==96 and not d.duplicated(['schedule','mode','seed']).any()
        assert (d.changed<=d.partial).all()
        ref = pd.read_csv(R/'scores.csv')
        ref = ref[(ref.band=='short')&(ref.arm==arm)&(ref.schedule!='shift_mean')]
        intact = d[d['mode']==('joint' if arm=='Coord' else 'original')]
        key = ['schedule','seed']
        cols = ['C_mean120','event_RMSE']
        eq(ref.set_index(key).sort_index()[cols],intact.set_index(key).sort_index()[cols])
        scores = d[d.schedule!='plan'].groupby(['seed','mode']).C_mean120.mean().unstack()
        for c in compare[compare.arm==arm].itertuples():
            ids = dict(all=SEEDS,original=SEEDS[:3],additional=SEEDS[3:])[c.cohort]
            v = scores.loc[ids]
            if c.comparison=='interaction':
                effect = v.joint-v['global']-v.local+v.original
            else:
                effect = v.joint-v[c.comparison.split('-')[1]]
            eq(effect.mean(),c.delta)
            eq(effect.std(),c.sd)
    print('Verified 72 label-free replays and fixed-weight interactions.')


if __name__=='__main__':
    verify()
    replay()
