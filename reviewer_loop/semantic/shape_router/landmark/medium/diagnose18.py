"""Development-only medium-first diagnostics, no vehicle identifiers exported."""
from base18 import *


def win(z,g):
    return (z>g)+.5*(z==g)


def diagnose():
    data=s.cohorts()
    rows=[]
    groups=[]
    masks0={}
    for i in SEEDS:
        for k in KEYS[1:]:
            d=data[k]
            z,r=f.load('Anchor',i,k,d)
            a=predictions(z,r,d)[0]
            t=s.curves('Times9',i,k,d)[0]
            mid=(r==1)&(band(d['n'])==1)
            long=(r==1)&(band(d['n'])==2)
            for label,m in [('medium',mid),('long',long)]:
                for name,pred in [('Anchor',a),('Times9',t)]:
                    groups.append(dict(seed=i,schedule=k,group=label,arm=name,n=m.sum(),age=d['age'][m].mean(),
                              events=d['hits'][m].sum(),rmst=-pred[m].mean(),sd=pred[m].std(),
                              repaired=-pred[m&d['hits']].mean(),time=d['u'][m&d['hits']].mean()))
            for j in np.flatnonzero(mid&d['hits']):
                valid=long&(d['u']>d['u'][j])
                m=mid&(d['u']>d['u'][j])
                if not valid.any():continue
                # Percentile vs all long histories, then restrict to eligible comparators.
                row=dict(seed=i,schedule=k,vehicle=d['id'][j],n=d['n'][j],age=d['age'][j],
                         time=d['u'][j],pairs=valid.sum(),within_pairs=m.sum())
                for name,p in [('a',a),('t',t)]:
                    row[name]=win(p[j],p[valid]).mean()
                    row[name+'_within']=win(p[j],p[m]).mean() if m.any() else np.nan
                    row[name+'_all']=win(p[j],p[long]).mean()
                rows.append(row)
    t=pd.DataFrame(rows)
    t['difference']=t.a-t.t
    t['impact']=t.difference*t.pairs/t.groupby(['seed','schedule']).pairs.transform('sum')/18
    t['lost']=t.difference<0
    t['horizon']=np.where(t.time<=36,'0-36',np.where(t.time<=84,'36-84','84-120'))
    t['history']=np.where(t.n<=18,'13-18','19-24')
    results=[]
    for key in ['schedule','horizon','history','all']:
        for group,x in (t.groupby(key) if key!='all' else [('all',t)]):
            by=x.groupby(['seed','schedule'])
            sums=by.pairs.transform('sum')
            def avg(j):return (x[j]*x.pairs/sums).sum()/len(by)
            results.append(dict(split=key,group=group,vehicles=x.vehicle.nunique(),occurrences=len(x),pairs=x.pairs.sum(),
                                age=x.age.mean(),time=x.time.mean(),lost=x.lost.mean(),anchor=avg('a'),times=avg('t'),
                                within_gap=(x.a_within-x.t_within).mean(),unfiltered=avg('a_all')-avg('t_all'),
                                impact=x.impact.sum()))
    ref=pd.read_csv(B17/'reports/cross.csv')
    for arm,key in [('Anchor','a'),('Times9','t')]:
        ref0=ref[ref.arm==arm].set_index(['seed','schedule'])
        for ix,x in t.groupby(['seed','schedule']):
            np.testing.assert_allclose(np.average(x[key],weights=x.pairs),ref0.at[ix,'mid_first'])
    bycar=t.groupby('vehicle').agg(impact=('impact','sum'),visits=('schedule','nunique'),lose=('lost','mean'))
    bycar['order']=np.arange(len(bycar))
    # Delete one distinct earlier vehicle at a time, renormalize each affected schedule.
    influence=[]
    for car in bycar.index:
        v=t[t.vehicle!=car]
        assert v.groupby(['seed','schedule']).ngroups==18
        val=(v.difference*v.pairs/v.groupby(['seed','schedule']).pairs.transform('sum')).sum()/18
        influence.append(val)
    tab=pd.DataFrame(results)
    tab.to_csv(OUT/'diagnosis.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'groups.csv',index=False)
    summary=dict(vehicles=len(bycar),all_losses=(bycar.lose==1).sum(),all_wins=(bycar.lose==0).sum(),
                 multiple_schedules=(bycar.visits>1).sum(),loo_min=min(influence),loo_max=max(influence),
                 top3=bycar.impact.nsmallest(3).sum(),positive=bycar.impact.clip(lower=0).sum(),
                 negative=bycar.impact.clip(upper=0).sum())
    pd.DataFrame([summary]).to_csv(OUT/'influence.csv',index=False)
    print(tab.round(5).to_string(index=False),summary,flush=True)


if __name__=='__main__':diagnose()
