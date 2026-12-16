"""Public aggregate verification with NumPy and pandas only."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
KEY=['seed','schedule']
SCORES=['C_mean120','C120','IBS','event_RMSE']


def same(a,b):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=1e-10,equal_nan=False)


def verify(folder,n):
    def read(name):return pd.read_csv(folder/(name+'.csv'))
    c=read('cross')
    counts=read('pairs')
    assert len(c)==18*n and not c.duplicated(KEY+['arm']).any()
    assert c.seed.nunique()==6 and c.schedule.nunique()==3
    p=counts.pivot(index=KEY,columns='subset',values='pairs')
    same(p.cross,p.mid_first+p.long_first)
    same(p.cross,p.age_near+p.age_far)
    ix=c.set_index(KEY+['arm'])
    weights=p.loc[c.set_index(KEY).index]
    for a,b in [('mid_first','long_first'),('age_near','age_far')]:
        same(c.cross.values*weights.cross.values,c[a].values*weights[a].values+c[b].values*weights[b].values)
    scores=read('scores')
    assert len(scores)==54*n and not scores.duplicated(KEY+['arm','group']).any()
    old=ROOT.parent/'retention'/'reports'

    ref=pd.read_csv(ROOT.parent/'medium/reports/scores.csv')
    ref=ref[ref.arm.isin(['Anchor','Times9'])]
    cols=KEY+['group','arm']
    same(scores.set_index(cols).loc[ref.set_index(cols).index,SCORES],ref[SCORES])
    same(p.mid_first,p.lower_first+p.upper_first)
    same(c.mid_first.values*weights.mid_first.values,
         c.lower_first.values*weights.lower_first.values+c.upper_first.values*weights.upper_first.values)
    same(scores[scores.group=='long'].set_index(KEY+['arm']).loc[ix.index,'C_mean120'],c.within_l)
    d=pd.read_csv(old/'length.csv')
    d=d[(d.earlier_band*d.comparison_band)==2].groupby(KEY)[['net','pairs']].sum()
    same(d.pairs,p.cross)
    vals=c.pivot(index=KEY,columns='arm',values='cross')
    same(vals.Anchor-vals.Times9,d.net/d.pairs)
    mean=scores.groupby(['group','arm','seed'])[SCORES].mean()
    cm=c.groupby(['arm','seed']).mean(numeric_only=True)
    paired=read('paired')
    for row in paired.itertuples():
        def get(arm):
            if row.metric in SCORES:return mean.loc[(row.group,arm),row.metric].values
            return cm.loc[arm,row.metric].values
        a,b=get(row.arm),get(row.control)
        v=a-b
        same([a.mean(),b.mean(),v.mean(),v.std(ddof=1)],[row.model,row.baseline,row.delta,row.sd])
        assert row.wins==(v<0 if row.metric in ('IBS','event_RMSE') else v>0).sum()
        assert row.low<=row.high and row.joint_low<=row.joint_high and 0<row.draws<=1000
    q=paired.dropna(subset=['main9_p'])
    assert len(q)==9 and set(q.control)=={'Times9','Anchor','Plain','FiLM','RankFiLM'}
    same(q.main9_low+q.main9_high,2*q.delta)
    audit=read('audit')
    assert len(audit)==54*n and not audit.duplicated(KEY+['arm','group']).any()
    for band,col in [('medium','within_m'),('long','within_l')]:
        tab=audit[audit.group==band].set_index(KEY+['arm']).loc[ix.index]
        same(tab.C,ix[col])
        if band=='long':
            ref=scores[scores.group==band].set_index(KEY+['arm']).loc[ix.index]
            same(tab.RMSE,ref.event_RMSE)
            same(tab.IBS,ref.IBS)
    gp=audit.groupby(['group','arm','seed'])[['C','IBS','RMSE']].mean()
    for row in read('audit_paired').itertuples():
        x=gp.loc[(row.group,row.arm),row.metric].values
        y=gp.loc[(row.group,row.control),row.metric].values
        same((x-y).mean(),row.delta)
        assert row.wins==((x>y) if row.metric=='C' else (x<y)).sum()
        assert 0<row.draws<=1000 and row.low<=row.high

    v=read('verified')
    assert len(v)==24 and v.steps.eq(64).all() and v.replay.max()<1e-6
    assert v.groupby('seed')[['sha','initial','source','weight']].nunique().eq(1).all().all()
    assert v.groupby('seed').orders.nunique().eq(1).all()
    assert v.groupby('seed').final.nunique().eq(4).all()
    u=read('updates')
    assert len(u)==204 and u.delta.gt(0).all()
    for arm,extra in [('Plain',0),('FiLM',524800),('Rank',0),('RankFiLM',524800)]:
        assert u[u.arm==arm].groupby('seed').n.sum().eq(6378385+extra).all()
    g=read('gradient')
    assert len(g)==24*64*5 and g.partition_error.count()==24*8*5
    assert g.partition_error.max()<.05
    assert g.guard.min()>-1.e-4
    assert not g.duplicated(['arm','seed','step','layer']).any()
    summary=read('blocks').set_index(['seed','arm','layer']).sort_index()
    for col in ['cos_rest','conflict','before','after','long_conflict','relative','cos01','cos02','cos12']:
        same(summary[col],g.groupby(['seed','arm','layer'])[col].mean())
    exposure=read('exposure')
    assert len(exposure)==12*64 and not exposure.duplicated(['arm','seed','step']).any()
    assert (exposure.pairs>=exposure.mid_pairs).all() and (exposure.earlier>=exposure.mid_earlier).all()
    fields=['seed','arm','step','schedule']
    check=g[g.layer=='Global'].merge(exposure,on=fields,validate='one_to_one')
    assert len(check)==12*64
    np.testing.assert_allclose(check.loss,check.base+.03*check['rank'],rtol=1e-6)
    same(check.loc[check.pairs==0,'rank'],0.)
    r=read('routes')
    dispatch=read('dispatch')
    keys=['seed','arm','schedule','expert']
    assert len(r)==18*5*9
    for col in ['from_anchor','from_teacher']:
        same(r.groupby(keys)[col].sum(),dispatch.set_index(keys).sort_index().n)
    assert r[(r.arm=='Anchor')&(r.expert!=r.reference)].from_anchor.sum()==0


if __name__=='__main__':
    for path in ROOT.glob('*.sha256'):
        for line in path.read_text().splitlines():
            sha,name=line.split()
            assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==sha
    for folder in [OUT]:
        verify(folder,6)
        current=pd.read_csv(folder/'scores.csv')
        ref=pd.read_csv(ROOT.parent/'modulation/reports/scores.csv')
        cols=KEY+['arm','group']
        target=ref[ref.arm.isin(['Plain','FiLM'])].set_index(cols)
        same(current.set_index(cols).loc[target.index,SCORES],target[SCORES])
    timing=pd.read_csv(OUT/'timing.csv')
    assert len(timing)==108 and not timing.duplicated(cols).any()
    assert timing.earlier.between(0,1).all()
    assert (timing.events+timing.known_free<=timing.n).all()
    audit=pd.read_csv(OUT/'audit.csv')
    for (a,group),t in timing.groupby(['arm','group']):
        ref='Plain' if a=='Rank' else 'FiLM'
        source,col=(current,'event_RMSE') if group=='all' else (audit,'RMSE')
        for field,arm in [('before',ref),('after',a)]:
            s=source[(source.arm==arm)&(source.group==group)].set_index(KEY)
            same(t[field],s.loc[t.set_index(KEY).index,col])
    g=pd.read_csv(OUT/'permutation.csv')
    assert len(g)==36 and not g.duplicated(KEY+['arm']).any() and g.unchanged.eq(0).all()
    fixed=pd.read_csv(OUT/'fixed.csv')
    pairs=pd.read_csv(OUT/'fixed_paired.csv')
    for model in ['RankFiLM','Rank']:
        modes=4 if model=='RankFiLM' else 2
        f=fixed[fixed.candidate==model]
        assert len(f)==18*3*modes and not f.duplicated(cols).any()
        org=f[f.arm=='Original']
        same(org['shift'],0)
        same(org.changed,0)
        for name in ('all','long'):
            x=current[(current.group==name)&(current.arm==model)].set_index(KEY)
            same(org[org.group==name].set_index(KEY).loc[x.index,['C','IBS','RMSE']],
                 x[['C_mean120','IBS','event_RMSE']])
        cross=pd.read_csv(OUT/'cross.csv')
        x=cross[cross.arm==model].set_index(KEY)
        same(org[org.group=='medium'].set_index(KEY).loc[x.index,'C'],x.within_m)
        gp=f.groupby(['group','arm','seed'])[['C','IBS','RMSE']].mean()
        report=pairs[pairs.candidate==model]
        assert len(report)==(modes-1)*9
        for row in report.itertuples():
            x=gp.loc[(row.group,row.arm),row.metric].values
            y=gp.loc[(row.group,'Original'),row.metric].values
            same([x.mean(),y.mean(),(x-y).mean()],[row.model,row.reference,row.delta])
            assert 0<row.draws<=1000 and row.low<=row.high
    direction=pd.read_csv(OUT/'direction.csv')
    assert len(direction)==18*3*4 and not direction.duplicated(KEY+['candidate','metric','arm']).any()
    for a in ['RankFiLM']:
        sub=direction[(direction.candidate==a)&(direction.arm=='Original')]
        t=sub.pivot(index=KEY,columns='metric',values='C')
        same(t,cross[cross.arm==a].set_index(KEY).loc[t.index,t.columns])
    gp=direction.groupby(['candidate','metric','arm','seed']).C.mean()
    for row in pd.read_csv(OUT/'direction_paired.csv').itertuples():
        x=gp.loc[(row.candidate,row.metric,row.arm)]
        y=gp.loc[(row.candidate,row.metric,'Original')]
        same((x-y).mean(),row.delta)
        assert (x>y).sum()==row.wins and row.low<=row.high
    signal=pd.read_csv(OUT/'signal.csv')
    assert len(signal)==144 and not signal.duplicated(KEY+['arm','metric']).any()
    same(signal.full-signal.off,signal.gain-signal.harm)
    for (arm,metric),tab in signal.groupby(['arm','metric']):
        x=cross[cross.arm==arm].set_index(KEY).loc[tab.set_index(KEY).index]
        same(x[metric],tab.full)
    stats=pd.read_csv(OUT/'interaction.csv')
    paired=pd.read_csv(OUT/'paired.csv').set_index(['arm','control','group','metric'])
    for row in stats.itertuples():
        def delta(a,b):return paired.loc[(a,b,row.group,row.metric),'delta']
        same(row.delta,delta('RankFiLM','FiLM')-delta('Rank','Plain'))
    print('B23 training, paired comparisons, direction and replay checks passed.')
