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
    q=paired.dropna(subset=['main7_p'])
    assert len(q)==7 and set(q.control)=={'Times9','TimesAux','Center','Shared'}
    same(q.main7_low+q.main7_high,2*q.delta)
    same(q.both7_low+q.both7_high,2*q.delta)
    for col in ['main7_p','both7_p']:assert q[col].between(1/1001,1).all()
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
    times=read('times')
    all_runs=pd.concat([v,times])
    assert len(v)==24 and len(times)==12 and all_runs.steps.eq(64).all()
    assert not all_runs.duplicated(['arm','seed']).any() and all_runs.replay.max()<1e-6
    assert all_runs.groupby('seed')[['orders','sha','weight']].nunique().eq(1).all().all()
    for table in [v[v.arm!='Plain'],times]:
        assert table.groupby('seed')[['initial','source']].nunique().eq(1).all().all()
    assert all_runs.groupby('seed').final.nunique().eq(6).all()
    u=read('updates')
    assert len(u)==192 and u.delta.gt(0).all()
    assert u.groupby(['seed','arm']).n.sum().eq(6378385).all()
    terms=read('terms')
    assert len(terms)==24*64 and not terms.duplicated(['arm','seed','step']).any()
    assert terms.aux.between(0,.1).all()
    probes=terms.dropna(subset=['extra_shared'])
    assert len(probes)==48 and probes[['main_shared','main_expert','extra_shared']].gt(0).all().all()
    assert probes.extra_expert.eq(0).equals(probes.arm.eq('Shared'))
    first=terms[terms.step.eq(0)].pivot(index='seed',columns='arm',values='original')
    same(first.Shared,first.Routed)
    same(first.TimesPlain,first.TimesAux)
    g=read('gradient')
    assert len(g)==24*64*5 and g.partition_error.count()==24*8*5
    assert g.partition_error.max()<.05
    assert g.guard.min()>-1.e-4
    assert not g.duplicated(['arm','seed','step','layer']).any()
    summary=read('blocks').set_index(['seed','arm','layer']).sort_index()
    for col in ['cos_rest','conflict','before','after','long_conflict','relative','cos01','cos02','cos12']:
        same(summary[col],g.groupby(['seed','arm','layer'])[col].mean())
    r=read('routes')
    dispatch=read('dispatch')
    keys=['seed','arm','schedule','expert']
    assert len(r)==18*5*9
    for col in ['from_anchor','from_teacher']:
        same(r.groupby(keys)[col].sum(),dispatch.set_index(keys).sort_index().n)
    assert r[(r.arm=='Anchor')&(r.expert!=r.reference)].from_anchor.sum()==0


def paths(folder,n,comparisons):
    cols=KEY+['arm','group']
    current=pd.read_csv(folder/'scores.csv')
    t=pd.read_csv(folder/'paths.csv')
    keys=['stage','mode','group',*KEY]
    assert len(t)==18*3*n*6 and not t.duplicated(keys).any()
    same(t[t['mode']=='Base']['shift'],0)
    audit=pd.read_csv(folder/'audit.csv')
    for group in ['all','medium','long','E1']:
        data=audit if group=='medium' else current
        vals=['C','IBS','RMSE'] if group=='medium' else ['C_mean120','IBS','event_RMSE']
        d=t[(t.group==group)&(t['mode']=='Full')].rename(columns={'stage':'arm'}).set_index(cols)
        same(d[['C','IBS','RMSE']],data.set_index(cols).loc[d.index,vals])
    gp=t.groupby(['group','stage','mode','seed'])[['C','IBS','RMSE','NLL']].mean()
    paired=pd.read_csv(folder/'paths_paired.csv')
    assert len(paired)==6*4*comparisons
    for row in paired.itertuples():
        x=gp.loc[(row.group,row.stage,row.mode),row.metric].values
        y=gp.loc[(row.group,row.ref,row.control),row.metric].values
        same((x-y).mean(),row.delta)
        assert ((x>y) if row.metric=='C' else (x<y)).sum()==row.wins
        assert 0<row.draws<=1000 and row.high>=row.low
    common=pd.read_csv(folder/'common.csv')
    assert len(common)==54*n and common.fraction.between(0,1).all()
    same(common.total,common.shared+common.specific)
    same(common.fraction,common.shared/common.total)


def check_specialty():
    t=pd.read_csv(OUT/'forced.csv')
    assert len(t)==18*4*5 and not t.duplicated(KEY+['stage','group']).any()
    assert (t.matched<=t.n).all()
    t['penalty']=np.where(t.group=='E2',-1,1)*(t.nll2-t.nll1)
    gp=t.groupby(['stage','group','seed']).penalty.mean()
    def get(stage,g):
        if g=='balanced':return .5*(get(stage,'E1')+get(stage,'E2'))
        return gp.loc[(stage,g)].values
    for row in pd.read_csv(OUT/'specialty.csv').itertuples():
        diff=get(row.stage,row.group)
        if row.control!='Zero':diff=diff-get(row.control,row.group)
        same(diff.mean(),row.delta)
        assert (diff>0).sum()==row.wins
    for folder,models in [(OUT,['Anchor','Center','Shared','Routed'])]:
        values=pd.read_csv(folder/'paths.csv')
        values=values[(values['mode']=='Full')&values.stage.isin(models)]
        cols=KEY+['stage','group']
        q=t[t.stage.isin(models)].set_index(cols)
        same(q.actual_C,values.set_index(cols).loc[q.index,'C'])


def diagnostics():
    read=lambda name:pd.read_csv(OUT/(name+'.csv'))
    p=read('precision')
    assert len(p)==14 and set(p.draws)=={1000,20000}
    ix=['arm','control']
    q=read('paired').dropna(subset=['main7_p']).set_index(ix).sort_index()
    cols=['low','high','main7_low','main7_high','main7_p']
    same(p[p.draws==1000].set_index(ix).sort_index()[cols],q[cols])
    x=read('cross').set_index(['arm',*KEY]).sort_index()
    score=read('scores')
    y=score[score.group=='all'].set_index(['arm',*KEY]).sort_index()
    def values(model,col):
        return (y if col in SCORES else x).loc[model,col].sort_index().values
    names=dict(all='C_mean120',medium='within_m',long='within_l')
    for row in read('interaction').itertuples():
        col=names.get(row.metric,row.metric)
        diff=values('TimesAux',col)-values('TimesPlain',col)
        if 'effect' in row.contrast:
            diff=values(row.contrast.split()[0],col)-values('Center',col)-diff
        same(diff.mean(),row.delta)
    for (group,arm,ref),t in read('differences').groupby(['group','arm','control']):
        col=names.get(group,group)
        same(t.sort_values(KEY).delta,values(arm,col)-values(ref,col))
        r=read('influence')
        r=r[(r.arm==arm)&(r.group==group)&(r.control==ref)]
        assert len(r)==2 and (r.sign_changes<=r.n).all()
        same(r.delta,t.delta.mean())
        same(r[['shift1','shift2','shift3']].iloc[0],t.groupby('schedule').delta.mean())
    sig=read('signal')
    assert len(sig)==72 and sig.count_share.between(0.,1.).all()
    assert (sig.same_count_pairs<=sig.pairs).all()


def follow():
    read=lambda name:pd.read_csv(OUT/('within_'+name+'.csv'))
    a=read('scores')
    assert len(a)==90 and not a.duplicated(['arm',*KEY]).any()
    v=read('verified').set_index('seed').sort_index()
    q=pd.read_csv(OUT/'verified.csv')
    q=q[q.arm=='Shared'].set_index('seed').sort_index()
    for col in ['orders','initial','source','sha']:assert v[col].equals(q[col])
    assert len(v)==6 and v.steps.eq(64).all() and v.replay.max()<1e-6
    assert read('updates').delta.gt(0).all()
    for row in read('paired').itertuples():
        p=a.groupby(['arm','seed'])[row.metric].mean()
        diff=p.loc['Within']-p.loc[row.control]
        same([row.delta,row.sd],[diff.mean(),diff.std()])
        assert 0<row.draws<=1000 and row.low<=row.high
    for f,cols in [('scores',SCORES),('cross',['within_m','within_l','mid_first','long_first'])]:
        data=pd.read_csv(OUT/(f+'.csv'))
        if f=='scores':data=data[data.group=='all']
        key=['arm',*KEY]
        m=a[a.arm!='Within'].set_index(key)
        same(m[cols],data.set_index(key).loc[m.index,cols])


if __name__=='__main__':
    for line in (p for f in ROOT.glob('*.sha256') for p in f.read_text().splitlines()):
        sha,name=line.split()
        if name.endswith('.npz') and not (ROOT/name).exists():continue
        raw=(ROOT/name).read_bytes()
        if not name.endswith('.npz'):raw=raw.replace(b'\r\n',b'\n')
        assert hashlib.sha256(raw).hexdigest()==sha
    verify(OUT,7)
    paths(OUT,4,24)
    check_specialty()
    diagnostics()
    follow()
    print('B26 aggregate checks passed')
