"""Paired C, C120, IBS and event RMSE under the B14 protocol."""
from final15 import MAIN,ARMS
from fit15 import *
from score14 import s,predictions,interval
from assess15 import summarize
from diagnose15 import run as diagnose
BASELINES=['Times9','Balanced','Same']
OTHER=['Parts','Coord','TimesAux','Mix','Flip','TimeGroup']
PAIRS=BASELINES+OTHER
C=s.COLS[0]


def predict(arm,i,k,d):
    if arm in ['Times9','Coord']:return s.curves(arm,i,k,d)
    if arm=='TimesAux':
        with np.load(B14/f'models/TimesAux/run{i}/{k}.npz') as old:
            for j in ('id','age'):np.testing.assert_array_equal(old[j],d[j])
            S=old['S']
        _,mu,S=s.a.areas(S,s.a.END)
        ibs=s.a.trapezoid(d['wc']*S**2+d['ws']*(1-S)**2,s.a.END,axis=1)/108
        return -mu,1-S[:,-1],ibs
    return predictions(*load_forced(arm,i,k,d),d)


def simultaneous(rows,tag):
    point=np.array([t['delta'] for t,v in rows])
    draws=np.stack([v for t,v in rows])
    sd=draws.std(1,ddof=1)
    z=(np.abs(draws-point[:,None])/sd[:,None]).max(0)
    q=np.quantile(z,.95)
    for (row,_),se in zip(rows,sd):
        row[tag+'_low']=row['delta']-q*se
        row[tag+'_high']=row['delta']+q*se
        row[tag+'_p']=(1+(z>=abs(row['delta']/se)).sum())/(len(z)+1)


def score():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rows,boots=[],{}
    for k,d in data.items():
        for arm in [*ARMS,'Times9','Balanced','Parts','Coord','TimesAux']:
            for i in SEEDS:
                pred=predict(arm,i,k,d)
                for band,mask in d['bands'].items():
                    use=k!='plan' and band in ('all','middle') and arm in [MAIN,*PAIRS]
                    v,sample=s.values(d,mask,pred,w[k] if use else None)
                    rows.append(dict(arm=arm,seed=i,schedule=k,band=band,**dict(zip(s.COLS,v))))
                    if use:boots[k,band,arm,i]=sample
        print(k,flush=True)
    scores=pd.DataFrame(rows)
    avg=scores[scores.schedule!='plan'].groupby(s.INDEX[1:],as_index=False)[s.COLS].mean()
    scores=pd.concat([scores,avg.assign(schedule='shift_mean')],ignore_index=True)
    ix=scores.set_index(s.INDEX)
    for name,arms in [('scores',['Times9','Coord','Balanced','Parts']),('times_detail',['TimesAux'])]:
        old=pd.read_csv(B14/f'reports/{name}.csv')
        ref=old[old.arm.isin(arms)].set_index(s.INDEX)
        np.testing.assert_allclose(ix.loc[ref.index,s.COLS],ref[s.COLS],atol=1e-10,rtol=0)
    scores.to_csv(OUT/'scores.csv',index=False)
    scores.groupby(s.INDEX[:-1])[s.COLS].mean().to_csv(OUT/'means.csv')
    report,primary=[],[]
    rng=np.random.default_rng(8134)
    for cohort,seeds in [('all',SEEDS),('first',FIRST),('later',SEEDS[3:])]:
        n=len(seeds)
        freq=rng.multinomial(n,np.full(n,1/n),size=1000)/n
        for key in ['shift_mean',*KEYS[1:]]:
            group=KEYS[1:] if key=='shift_mean' else [key]
            for band in ['all','middle']:
                for ref in PAIRS:
                    samples=np.stack([np.mean([boots[k,band,MAIN,i]-boots[k,band,ref,i] for k in group],axis=0)
                                      for i in seeds])
                    for j,m in enumerate(s.COLS):
                        delta=np.array([ix.at[(key,band,MAIN,i),m]-ix.at[(key,band,ref,i),m] for i in seeds])
                        stats,fixed=interval(delta,samples[:,j],freq)
                        row=dict(cohort=cohort,schedule=key,band=band,control=ref,metric=m,seeds=n,
                                 wins=(delta>0 if j<2 else delta<0).sum(),**stats)
                        report.append(row)
                        if cohort=='all' and key=='shift_mean' and m==C:primary.append((row,fixed))
    simultaneous([(r,x) for r,x in primary if r['control'] in BASELINES and r['band']=='all'],'main3')
    simultaneous([(r,x) for r,x in primary if r['control'] in BASELINES],'main6')
    simultaneous([(r,x) for r,x in primary if r['control'] in ['Times9','Coord','Parts']],'prev6')
    t=pd.DataFrame(report)
    t.to_csv(OUT/'paired.csv',index=False)
    print(t.dropna(subset=['main3_p']).round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    summarize(['Balanced',*ARMS],MAIN,['Balanced','Same','Mix','Flip','TimeGroup'])
    diagnose(MAIN)
    score()
