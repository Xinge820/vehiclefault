"""B12 matched vehicle/seed inference. Prespecified contrasts use three-shift means."""
import argparse
import numpy as np
import pandas as pd
from context12 import HERE,B10,SEEDS,FIRST,NEW,s,KEYS,read,conditional
from fit12 import ARM,verify

MEAN='shift_mean'
C=s.COLS[0]
PRIMARY=('all','middle')
MAIN=((ARM,'Times9'),(ARM,'Coord'),('Coord','Times9'))
FIXED=(('B10On','Coord'),(ARM,'B12Off'),(ARM,'B10On'),('B12Off','Coord'))
NORM=(('Norm','Times9'),('Norm','Coord'),('Norm','Stable'))
OTHER=('short','middle','long')


def cross_boot(d,risk,w):
    """C with middle as the first repair and one length band as the comparator."""
    first,pairs=s.a.matrices(d['u'],d['event'])
    use=d['bands']['middle'][first]
    i=first[use]
    m=pairs[use]
    credit=s.a.credit(risk,i,m)
    left=w[:,i]
    for name in OTHER:
        group=d['bands'][name]
        right=w[:,group]
        def total(values):
            return ((right@values[:,group].T.astype('f'))*left).sum(1,dtype='d')
        den=total(m)
        assert den.min()>0
        yield name,total(credit)/den


def collect(data,arms,seeds):
    w=s.grid.paired_weights(data)
    rows,cross,boots=[],[],{}
    for k,d in data.items():
        for arm in arms:
            for seed in seeds:
                pred=read(arm,seed,k,d)
                for band,use in d['bands'].items():
                    weight=w[k] if k!='plan' and band in PRIMARY else None
                    point,draw=s.values(d,use,pred,weight)
                    rows.append(dict(schedule=k,band=band,arm=arm,seed=seed,**dict(zip(s.COLS,point))))
                    if draw is not None:
                        for metric,z in zip(s.COLS,draw):
                            boots[k,band,arm,seed,metric]=z
                n,vals=conditional(d,pred[0])
                if k!='plan':
                    for other,z in cross_boot(d,pred[0],w[k]):
                        if other=='middle':
                            np.testing.assert_allclose(z,boots[k,'middle',arm,seed,C],rtol=0,atol=1e-12)
                        else:
                            boots[k,'middle_'+other,arm,seed,C]=z
                for j,v in enumerate(vals):
                    cross.append(dict(schedule=k,arm=arm,seed=seed,first=OTHER[j//3],other=OTHER[j%3],
                                      pairs=n[j],C=v,contribution=v*n[j]/n.sum()))
        print('Scored',k,flush=True)
    df=pd.DataFrame(rows)
    mean=df[df.schedule!='plan'].groupby(s.INDEX[1:],as_index=False)[s.COLS].mean()
    df=pd.concat([df,mean.assign(schedule=MEAN)],ignore_index=True)
    return df,pd.DataFrame(cross),boots


def interval(points,draws,freq):
    fixed=draws.mean(0)
    joint=np.einsum('ji,ij->i',draws,freq)
    lo,hi=np.quantile(fixed,[.025,.975])
    jl,jh=np.quantile(joint,[.025,.975])
    return dict(delta=points.mean(),sd=points.std(ddof=1),low=lo,high=hi,joint_low=jl,joint_high=jh),fixed


def simultaneous(primary):
    assert len(primary)==4
    x=np.stack([v for _,v in primary])
    effect=np.array([r['delta'] for r,_ in primary])
    sd=x.std(1,ddof=1)
    z=(np.abs(x-effect[:,None])/sd[:,None]).max(0)
    q=np.quantile(z,.95)
    for (row,_),se in zip(primary,sd):
        row.update(sim_low=row['delta']-q*se,sim_high=row['delta']+q*se,
                   p_family=(1+(z>=abs(row['delta']/se)).sum())/(len(z)+1))


def paired(scores,cross,boots,comparisons):
    points={}
    for r in scores.itertuples():
        for metric in s.COLS:
            points[r.schedule,r.band,r.arm,r.seed,metric]=getattr(r,metric)
    for r in cross.itertuples():
        if r.first=='middle' and r.other!='middle':
            points[r.schedule,'middle_'+r.other,r.arm,r.seed,C]=r.C
    rng=np.random.default_rng(8134)
    reps=len(next(iter(boots.values())))
    rows,primary=[],[]
    for cohort,seeds in [('all',SEEDS),('original',FIRST),('additional',NEW)]:
        n=len(seeds)
        freq=rng.multinomial(n,np.full(n,1/n),size=reps)/n
        for k in (MEAN,*KEYS[1:]):
            keys=KEYS[1:] if k==MEAN else [k]
            for band in (*PRIMARY,'middle_short','middle_long'):
                for arm,control in comparisons:
                    for metric in (s.COLS if band in PRIMARY else [C]):
                        def pair(table):
                            return np.stack([np.mean([table[t,band,arm,i,metric]-
                                                      table[t,band,control,i,metric] for t in keys],axis=0)
                                             for i in seeds])
                        vals=pair(points)
                        result,x=interval(vals,pair(boots),freq)
                        wins=(vals>0 if metric in s.COLS[:2] else vals<0).sum()
                        row=dict(schedule=k,band=band,cohort=cohort,arm=arm,control=control,metric=metric,
                                 wins=wins,seeds=n,**result)
                        rows.append(row)
                        if (comparisons==MAIN and k==MEAN and cohort=='all' and band in PRIMARY
                                and arm==ARM and metric==C):
                            primary.append((row,x))
    if comparisons==MAIN:
        simultaneous(primary)
    return pd.DataFrame(rows)


def run(stage='reports'):
    dest=HERE/stage
    dest.mkdir(exist_ok=True)
    comparisons={'reports':MAIN,'fixed':FIXED,'norm':NORM}[stage]
    arms=sorted({arm for pair in comparisons for arm in pair})
    meta=pd.DataFrame([verify(seed) for seed in SEEDS] if ARM in arms else [])
    scores,cross,boots=collect(s.cohorts(),arms,SEEDS)
    reference=pd.read_csv(B10/'reports/scores.csv')
    ref=reference[reference.arm.isin(arms)].set_index(s.INDEX)
    points=scores.set_index(s.INDEX)
    np.testing.assert_allclose(points.loc[ref.index,s.COLS],ref[s.COLS],atol=1e-10,rtol=0)
    for r in meta.itertuples():
        np.testing.assert_allclose(points.loc[('plan','all',ARM,r.seed),'C120'],r.plan_C120,atol=1e-10,rtol=0)
    stats=paired(scores,cross,boots,comparisons)
    summary=scores.groupby(s.INDEX[:-1])[s.COLS]
    for name,table in [('scores',scores),('cross',cross),('paired',stats),
                       ('means',summary.mean().reset_index()),('sd',summary.std().reset_index())]:
        table.to_csv(dest/(name+'.csv'),index=False)
    if stage=='reports':
        meta.to_csv(dest/'verified.csv',index=False)
    print(stats[(stats.cohort=='all')&(stats.metric==C)&(stats.schedule==MEAN)].round(6).to_string(index=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    stage=cli.add_mutually_exclusive_group()
    stage.add_argument('--fixed',dest='stage',action='store_const',const='fixed')
    stage.add_argument('--norm',dest='stage',action='store_const',const='norm')
    run(cli.parse_args().stage or 'reports')
