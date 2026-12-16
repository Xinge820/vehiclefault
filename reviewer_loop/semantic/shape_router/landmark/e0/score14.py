"""Matched vehicle resampling. Same schedules, RMST120, metrics and B13 reference."""
from fit14 import HERE,BASE,OUT,SEEDS,FIRST,KEYS,TRAIN,np,pd,targets,expit,block,losses
from final14 import ARMS,CANDIDATE
from experts13 import matching
import score10 as s
from score13 import prior
interval=prior.interval

COMPARATORS=['Times9','Coord','Parts']
MAIN=[*COMPARATORS,*ARMS]
EXTRA=['Center','Residual','Separate','Moment','MomentShared']
REF=['Times9','Coord','Parts','Tied','Mean','Joint']
C=s.COLS[0]


def raw(arm,i,k,d):
    with np.load(HERE/'forced'/arm/f'run{i}/{k}.npz') as f:
        for name in ('id','age'):
            np.testing.assert_array_equal(f[name],d[name])
        r=f['router']
        z=f['forced'].astype(float)
    with np.load(HERE/f'forced/Parts/run{i}/{k}.npz') as ref:
        np.testing.assert_array_equal(r,ref['router'])
    return z,r


def predictions(z,r,d):
    S=np.exp(-np.logaddexp(0,z[np.arange(len(z)),r]).cumsum(1))
    _,mu,S=s.a.areas(S,s.a.END)
    ibs=s.a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2,s.a.END,axis=1)/108
    return -mu,1-S[:,-1],ibs


def simultaneous(rows):
    assert len(rows)==6
    diff=np.array([x['delta'] for x,_ in rows])
    draws=np.stack([v for _,v in rows])
    sd=draws.std(1,ddof=1)
    maxz=np.max(np.abs(draws-diff[:,None])/sd[:,None],axis=0)
    critical=np.quantile(maxz,.95)
    for (row,_),se in zip(rows,sd):
        row.update(sim_low=row['delta']-critical*se,sim_high=row['delta']+critical*se,
                   p_family=(1+(maxz>=abs(row['delta']/se)).sum())/(len(maxz)+1))


def survival(data,w):
    rows,boot=[],{}
    for k,d in data.items():
        for arm in MAIN+EXTRA:
            for i in (FIRST if arm in EXTRA else SEEDS):
                if arm in ['Times9','Coord']:
                    pred=s.curves(arm,i,k,d)
                else:
                    pred=predictions(*raw(arm,i,k,d),d)
                for band,g in d['bands'].items():
                    sample=w[k] if k!='plan' and band in ('all','middle') and arm in REF+[CANDIDATE] else None
                    obs,v=s.values(d,g,pred,sample)
                    rows.append(dict(arm=arm,seed=i,schedule=k,band=band,**dict(zip(s.COLS,obs))))
                    if v is not None:
                        boot[arm,i,k,band]=v
        print('Scored',k,flush=True)
    t=pd.DataFrame(rows)
    av=t[t.schedule!='plan'].groupby(['arm','seed','band'],as_index=False)[s.COLS].mean()
    t=pd.concat([t,av.assign(schedule='shift_mean')],ignore_index=True)
    t.to_csv(OUT/'scores.csv',index=False)
    t.groupby(s.INDEX[:-1])[s.COLS].mean().to_csv(OUT/'means.csv')
    ref=pd.read_csv(BASE/'reports/scores.csv')
    ref=ref[ref.arm.isin(COMPARATORS)].set_index(s.INDEX)
    ix=t.set_index(s.INDEX)
    np.testing.assert_allclose(ix.loc[ref.index,s.COLS],ref[s.COLS],rtol=0,atol=1e-10)
    report,primary=[],[]
    rng=np.random.default_rng(8134)
    for cohort,seeds in [('all',SEEDS),('first',FIRST),('later',SEEDS[3:])]:
        n=len(seeds)
        freq=rng.multinomial(n,np.full(n,1/n),size=1000)/n
        for band in ['all','middle']:
            for name in ['shift_mean',*KEYS[1:]]:
                keys=KEYS[1:] if name=='shift_mean' else [name]
                for control in REF:
                    draws=np.stack([np.mean([boot[CANDIDATE,i,k,band]-boot[control,i,k,band]
                                              for k in keys],axis=0) for i in seeds])
                    for j,metric in enumerate(s.COLS):
                        delta=np.array([ix.loc[(name,band,CANDIDATE,i),metric]-
                                        ix.loc[(name,band,control,i),metric] for i in seeds])
                        stats,fixed=interval(delta,draws[:,j],freq)
                        row=dict(cohort=cohort,band=band,schedule=name,arm=CANDIDATE,control=control,
                                 metric=metric,seeds=n,wins=(delta>0 if j<2 else delta<0).sum(),**stats)
                        report.append(row)
                        if (cohort,metric,name)==('all',C,'shift_mean') and control in COMPARATORS:
                            primary.append((row,fixed))
    simultaneous(primary)
    df=pd.DataFrame(report)
    df.to_csv(OUT/'paired.csv',index=False)
    print(df.dropna(subset=['sim_low']).round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    data=s.cohorts()
    survival(data,s.grid.paired_weights(data))
