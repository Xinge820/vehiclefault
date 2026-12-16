"""Within-pair endpoint swaps, overlap of subgroups and leave-one-vehicle-out checks."""
import numpy as np
import pandas as pd
from audit11 import HERE,SEEDS,cohorts,curves,across,KEYS,a


def hit(x,y):
    return (x>y)+.5*(x==y)


def swaps(ids,z,risk,ages):
    # Model scores always refer to the same rolling 120-unit prediction task.
    rows=[]
    for k in KEYS[2:]:
        left,right=z['shift1'],z[k]
        same,l,r=np.intersect1d(left['pair'],right['pair'],assume_unique=True,return_indices=True)
        i,j=np.divmod(same,len(ids))
        L,R=risk['shift1'],risk[k]
        parts=[]
        for u,v in ((L,L),(L,R),(R,L),(R,R)):
            x,y=u[:,:,i],v[:,:,j]
            assert np.isfinite(x).all() and np.isfinite(y).all()
            t=hit(x,y).mean(axis=1)
            parts.append(t)
        ll,lr,rl,rr=parts
        early=((rl-ll)+(rr-lr))/2
        other=((lr-ll)+(rr-rl))/2
        np.testing.assert_allclose(early+other,rr-ll,atol=1e-10)
        np.testing.assert_allclose(ll,left['credit'][:,l],atol=1e-10)
        np.testing.assert_allclose(rr,right['credit'][:,r],atol=1e-10)
        later=ages[k][i]>ages['shift1'][i]
        for group,m in [('all',np.ones_like(later)),('later',later),('earlier',~later)]:
            if not m.any():
                continue
            for ix,name in enumerate(('ours','times','gap')):
                def value(x):
                    y=x[:,m].mean(1)
                    return y[ix] if ix<2 else y[0]-y[1]
                rows.append(dict(to=k,measure=name,first_check=group,pairs=m.sum(),
                                 first_cars=len(np.unique(i[m])),left=value(ll),right=value(rr),
                                 first_path=value(early),opponent_path=value(other),total=value(rr-ll)))
    return pd.DataFrame(rows)


def groups(key,d,t):
    i=t['first']
    age=d['age'][i]<135.2
    mid=(d['n'][i]>12)&(d['n'][i]<=24)
    late=d['u'][i]>80
    group=4*age.astype(int)+2*mid.astype(int)+late.astype(int)
    rows=[]
    gap=t['gap'].mean(0)
    for code in range(8):
        use=group==code
        rows.append(dict(schedule=key,earlier=int(code>=4),medium=int(bool(code&2)),late_repair=int(code%2),
                         pairs=use.sum(),first_vehicles=len(np.unique(i[use])),share=use.mean(),
                         gap=gap[use].mean() if use.any() else np.nan,contribution=gap[use].sum()/len(gap)))
    return rows


def standard(t):
    # Standardize one stratum at a time, separately for each shifted comparison.
    rows=[]
    for axis in [('earlier',),('medium',),('late_repair',),('earlier','medium','late_repair')]:
        tab=t.groupby(['schedule',*axis])[['share','contribution']].sum()
        left=tab.loc['shift1']
        for k in KEYS[2:]:
            right=tab.loc[k]
            l=left.contribution/left.share
            r=right.contribution/right.share
            assert np.isfinite(l).all() and np.isfinite(r).all()
            mix=((right.share-left.share)*(l+r)/2).sum()
            within=((r-l)*(left.share+right.share)/2).sum()
            total=right.contribution.sum()-left.contribution.sum()
            np.testing.assert_allclose(mix+within,total,atol=1e-10)
            rows.append(dict(to=k,grouping='+'.join(axis),mix=mix,within=within,total=total))
    return pd.DataFrame(rows)


def omit(z,ids):
    changes=[]
    for k in KEYS[1:]:
        p=z[k]['pair']
        gap=z[k]['gap'].mean(0)
        i,j=np.divmod(p,len(ids))
        n=np.bincount(i,minlength=len(ids))+np.bincount(j,minlength=len(ids))
        diff=np.bincount(i,weights=gap,minlength=len(ids))+np.bincount(j,weights=gap,minlength=len(ids))
        left=(gap.sum()-diff)/(len(p)-n)
        changes.append(left)
    table=[]
    for k,v in zip([*KEYS[1:],'shift1_minus_23'],[*changes,changes[0]-np.mean(changes[1:],axis=0)]):
        table.append(dict(schedule=k,low=v.min(),high=v.max(),n_positive=int((v>0).sum())))
    return pd.DataFrame(table)


def run(folder,readers):
    data=cohorts()
    ids=np.unique(np.concatenate([d['id'] for d in data.values()]))
    risk,ages={},{}
    z={}
    for k,d in data.items():
        scores=np.full((2,len(SEEDS),len(ids)),np.nan)
        ix=np.searchsorted(ids,d['id'])
        ages[k]=np.full(len(ids),np.nan)
        ages[k][ix]=d['age']
        for i,read in enumerate(readers.values()):
            for j,s in enumerate(SEEDS):
                scores[i,j,ix]=read(s,k,d)
        risk[k]=scores
        fast={name:lambda s,key,d,i=i:scores[i,list(SEEDS).index(s),ix] for i,name in enumerate(readers)}
        z[k]=across(k,d,ids,fast)
    joint=pd.DataFrame([row for k in KEYS for row in groups(k,data[k],z[k])])
    joint.to_csv(folder/'joint.csv',index=False)
    for name,df in [('swap',swaps(ids,z,risk,ages)),('omit',omit(z,ids)),('standard',standard(joint))]:
        print(df.round(6).to_string(index=False))
        df.to_csv(folder/(name+'.csv'),index=False)


if __name__=='__main__':
    run(HERE/'audit',{arm:lambda s,k,d,arm=arm:curves(arm,s,k,d)[0] for arm in ['Coord','Times9']})
