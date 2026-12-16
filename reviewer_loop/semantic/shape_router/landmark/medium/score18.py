"""Vehicle-paired inference including both directions of E1 medium/long comparisons."""
from fit18 import *
from score15 import simultaneous
from collections import defaultdict

REF=['Times9','Anchor','Near']
MODELS=REF+ARMS
NAMES=['cross','mid_first','long_first','age_near','age_far','within_m','within_l','lower_first','upper_first','long_vs_lower']


def masks(n,age,u,e):
    ix,p=s.a.matrices(u,e)
    g=band(n)
    ml=p&(g[ix,None]==1)&(g[None,:]==2)
    lm=p&(g[ix,None]==2)&(g[None,:]==1)
    near=np.abs(age[ix,None].astype(float)-age[None,:])<=12.
    return ix,[ml|lm,ml,lm,(ml|lm)&near,(ml|lm)&~near,
               p&(g[ix,None]==1)&(g[None,:]==1),p&(g[ix,None]==2)&(g[None,:]==2),
               ml&(n[ix,None]<=18),ml&(n[ix,None]>18),lm&(n[None,:]<=18)]


def predict(arm,i,k,d):
    if arm=='Times9':return s.curves(arm,i,k,d)
    z,r=load(arm,i,k,d)
    return predictions(z,r,d)


def summarize():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rows,detail,counts=[],[],[]
    store=defaultdict(list)
    for i in SEEDS:
        for k in KEYS[1:]:
            d=data[k]
            r=load('Anchor',i,k,d)[1]
            m=r==1
            ix,groups=masks(d['n'][m],d['age'][m],d['u'][m],d['event'][m])
            weights=w[k][:,m].copy()
            def total(a):
                return ((weights@a.T.astype('f'))*weights[:,ix]).sum(1,dtype=float)
            den=[total(g) for g in groups]
            for name,g in zip(NAMES,groups):
                counts.append(dict(seed=i,schedule=k,subset=name,pairs=g.sum(),
                    earlier=g.any(1).sum(),comparators=g.any(0).sum()))
            for arm in MODELS:
                pred=predict(arm,i,k,d)
                for group,mask in [('all',r>=0),('E1',m),('long',m&(d['n']>=25))]:
                    v,draw=s.values(d,mask,pred,w[k])
                    rows.append(dict(seed=i,schedule=k,arm=arm,group=group,**dict(zip(s.COLS,v))))
                    for j,name in enumerate(s.COLS):
                        store[arm,group,name].append(np.r_[v[j],draw[j]])
                risk=pred[0][m]
                row=dict(seed=i,schedule=k,arm=arm)
                for name,g,h in zip(NAMES,groups,den):
                    c=s.a.credit(risk,ix,g)
                    row[name]=c.sum()/g.sum() if g.any() else np.nan
                    q=np.divide(total(c),h,out=np.full(len(h),np.nan),where=h>0)
                    store[arm,'E1',name].append(np.r_[row[name],q])
                detail.append(row)
        pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
        pd.DataFrame(detail).to_csv(OUT/'cross.csv',index=False)
        pd.DataFrame(counts).to_csv(OUT/'pairs.csv',index=False)
        print('Scored',i,flush=True)
    rows=[]
    primary=[]
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    for arm in ARMS:
        for ref in (REF+[a for a in ARMS if a!=MAIN] if arm==MAIN else ['Anchor','Times9']):
            for group in ['all','E1','long']:
                for name in list(s.COLS)+(NAMES if group=='E1' else []):
                    def get(a):return np.stack(store[a,group,name]).reshape(6,3,-1).mean(1)
                    a,b0=get(arm),get(ref)
                    delta=a-b0
                    valid=np.isfinite(delta[:,1:]).all(0)
                    pts=delta[:,0]
                    high=name not in ['IBS','event_RMSE']
                    if not valid.any() or not np.isfinite(pts).all():continue
                    stats,fixed=interval(pts,delta[:,1:][:,valid],freq[valid])
                    row=dict(arm=arm,control=ref,group=group,metric=name,model=a[:,0].mean(),baseline=b0[:,0].mean(),
                             wins=(pts>0 if high else pts<0).sum(),draws=valid.sum(),**stats)
                    rows.append(row)
                    if arm==MAIN and ref in REF and group=='all' and name==s.COLS[0]:
                        primary.append((row,fixed))
    simultaneous(primary,'main3')
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'paired.csv',index=False)
    print(t[(t.control=='Anchor')&t.metric.isin(['C_mean120','cross','mid_first','long_first'])].round(6).to_string(index=False))


if __name__=='__main__':summarize()
