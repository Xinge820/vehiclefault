"""Check public aggregates. No vehicle-level data, GPU or training environment needed."""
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
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),atol=1e-10,rtol=0,equal_nan=False)


def check_diff(v,row):
    same([v.mean(),v.std(ddof=1)],[row.delta,row.sd])
    assert row.wins==(v>0 if row.metric in COLS[:2] else v<0).sum()
    assert row.low<=row.high and row.joint_low<=row.joint_high


def scores():
    a=load('scores')
    assert len(a)==1440 and not a.duplicated(INDEX).any() and np.isfinite(a[COLS]).all().all()
    ix=a.set_index(INDEX)
    for file,arms in [('scores',['Times9','Coord','Balanced','Parts']),('times_detail',['TimesAux'])]:
        t=pd.read_csv(ROOT.parent/'e0'/'reports'/(file+'.csv'))
        r=t[t.arm.isin(arms)].set_index(INDEX)
        same(r[COLS],ix.loc[r.index,COLS])
    means=a.groupby(INDEX[:-1])[COLS].mean()
    same(means,load('means').set_index(INDEX[:-1]).loc[means.index,COLS])
    shifted=a[a.schedule.isin(KEYS)].groupby(INDEX[1:])[COLS].mean()
    same(shifted,ix.loc['shift_mean'].loc[shifted.index,COLS])
    p=load('paired')
    assert len(p)==864
    for row in p.itertuples():
        seeds={'first':SEEDS[:3],'later':SEEDS[3:],'all':SEEDS}[row.cohort]
        assert row.seeds==len(seeds)
        v=np.array([ix.at[(row.schedule,row.band,'Phase',i),row.metric]-
                    ix.at[(row.schedule,row.band,row.control,i),row.metric] for i in seeds])
        check_diff(v,row)
    for name,n in [('main3',3),('main6',6),('prev6',6)]:
        t=p.dropna(subset=[name+'_p'])
        assert len(t)==n and t[name+'_p'].between(0,1).all()
        same(t[name+'_low']+t[name+'_high'],2*t.delta)
    d=load('extra_dispatch').groupby(['arm','seed'])[COLS].mean()
    for arm in ('TimeShared','TimeGroup','Balanced'):
        same(d.loc[arm],shifted.loc[('all',arm),:])
    d=pd.concat([d,shifted.loc['all'].loc[['Times9']]])
    extra=load('extra_paired')
    assert len(extra)==120
    for row in extra.itertuples():
        check_diff(d.loc[row.arm,row.metric]-d.loc[row.control,row.metric],row)
    q=load('precision')
    assert len(q)==20 and set(q.draws)=={1000,20000}
    for row in q.itertuples():
        if row.arm=='Phase':
            ref=p.dropna(subset=['main3_p']).set_index('control').loc[row.control]
            if row.draws==1000:same([row.main3_low,row.main3_high,row.main3_p],ref[['main3_low','main3_high','main3_p']])
        else:
            ref=extra[(extra.arm==row.arm)&(extra.control==row.control)&(extra.metric==COLS[0])].iloc[0]
        same(row.delta,ref.delta)
        same(row.all10_low+row.all10_high,2*ref.delta)
        if row.draws==1000:same([row.low,row.high],[ref.low,ref.high])


def groups(prefix,n):
    t=load(prefix+'dispatch')
    assert len(t)==n*18 and not t.duplicated(['arm','seed','schedule']).any()
    counts=load(prefix+'counts')
    assert len(counts)==54
    freq=counts.pivot(index=['seed','schedule'],columns='expert',values='n')
    f=freq.loc[pd.MultiIndex.from_frame(t[['seed','schedule']])].to_numpy(float)
    f/=f.sum(1,keepdims=True)
    g=t[[f'g{j}_e{k}' for j in range(3) for k in range(3)]].to_numpy().reshape(-1,3,3)
    same(t.nll,(np.diagonal(g,axis1=1,axis2=2)*f).sum(1))
    forced=(g*f[:,:,None]).sum(1)
    same(t.matching,(forced*f).sum(1)-t.nll)
    for j in range(3):
        t[f'E{j}_nll']=g[:,j,j]
        t[f'E{j}_gap']=1.5*(g[:,j,j]-g[:,j].mean(1))
        t[f'force_{j}']=forced[:,j]-t.nll
        for k in range(3):
            if k!=j:t[f'E{j}_vs{k}']=g[:,j,j]-g[:,j,k]
            if k>j:t[f'swap_{j}{k}']=.5*(g[:,j,k]+g[:,k,j]-g[:,j,j]-g[:,k,k])
    t['swap_avg']=t[['swap_01','swap_02','swap_12']].mean(1)
    same(t.swap_12,t.swap)
    agg=t.groupby(['arm','seed']).mean(numeric_only=True)
    for row in load(prefix+'effects').itertuples():
        assert row.low<=row.high
        if row.metric=='rule_minus_actual':continue
        def value(arm):
            return agg.loc[arm,row.metric].loc[SEEDS].values
        v=value(row.arm)-(0 if row.control=='zero' else value(row.control))
        same([v.mean(),v[:3].mean(),v[3:].mean()],[row.delta,row.first,row.later])
        assert (v>1e-14).sum()==row.positive and (v< -1e-14).sum()==row.negative


def verify():
    for name in ['plan','trial','switch','roles']:
        for line in (ROOT/(name+'.sha256')).read_text().splitlines():
            h,p=line.split()
            assert hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,p
    for prefix in ['','Roles/','Both/']:
        a=load(prefix+'replay')
        assert len(a)==24 and not a.duplicated(['seed','schedule']).any()
        assert (a.route_changes==0).all() and a.curve_max.max()<1e-6 and a.rmst_max.max()<1.2e-4
        assert a.groupby('seed').adapter.nunique().eq(1).all()
    scores()
    groups('',8)
    groups('extra_',9)
    assert len(load('pilot'))==171
    c=load('confusion').set_index(['seed','schedule','teacher']).sort_index()
    t=load('counts').set_index(['seed','schedule','expert']).sort_index()
    same(c.groupby(level=[0,1]).sum().to_numpy().ravel(),t.n)
    same(np.diagonal(c.to_numpy().reshape(-1,3,3),axis1=1,axis2=2).ravel(),t.teacher_agrees)
    for arm in ['Phase','Balanced']:
        a=load('bins_'+arm)
        same(a.event_gap+a.survival_gap,a.gap)
    for row in load('crossover').itertuples():
        z=load('crossover_seeds')
        x=z[z.arm==row.arm]
        assert len(x)==6 and (x.swap>0).sum()==row.positive
        same(x.swap.mean(),row.swap)
    print('Verified B15 rankings, dispatch, paired differences, crossover and 72 replay aggregates.')


if __name__=='__main__':verify()
