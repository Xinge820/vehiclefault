"""Account for the E1 concordance gap using only comparable pairs inside E1."""
from final16 import *


def pairs_by_length(d,r,base,other):
    use=r==1
    n=d['n'][use]
    ix,p=s.a.matrices(d['u'][use],d['event'][use])
    diff=s.a.credit(base[use],ix,p)-s.a.credit(other[use],ix,p)
    assert np.isclose(diff.sum()/p.sum(),s.a.simple(base[use],d['u'][use],d['event'][use])-
                      s.a.simple(other[use],d['u'][use],d['event'][use]))
    bands=np.digitize(n,[13,25])
    for j in range(3):
        for k in range(3):
            match=(bands[ix,None]==j)&(bands[None,:]==k)
            count=(p&match).sum()
            gain=diff[match].sum()
            yield dict(earlier_band=j,comparison_band=k,earlier=int((bands[ix]==j).sum()),
                       pairs=count,total=p.sum(),net=gain,contribution=gain/p.sum())


def run():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    pts,draws,rows,detail={},{},[],[]
    for k in KEYS[1:]:
        d=data[k]
        for i in SEEDS:
            ref=s.curves('Times9',i,k,d)
            preds={'Times9':ref}
            for arm in [MAIN,'Rank','SoftRank']:
                z,r=load(arm,i,k,d)
                pred=predictions(z,r,d)
                preds[arm]=pred
                if arm==MAIN:
                    rows.extend(dict(seed=i,schedule=k,**v) for v in pairs_by_length(d,r,pred[0],ref[0]))
            for arm,pred in preds.items():
                for group,m in [('all',r>=0),('E1',r==1)]:
                    value,boot=s.values(d,m,pred,w[k])
                    pts[arm,group,k,i]=value
                    draws[arm,group,k,i]=boot
                    detail.append(dict(arm=arm,band=group,schedule=k,seed=i,**dict(zip(s.COLS,value))))
    pd.DataFrame(rows).to_csv(OUT/'length.csv',index=False)
    pd.DataFrame(detail).to_csv(OUT/'rank_detail.csv',index=False)
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    results=[]
    for band in ('all','E1'):
        def matrix(d,arm):
            return np.stack([np.mean([d[arm,band,k,i] for k in KEYS[1:]],axis=0) for i in SEEDS])
        for arm in ['Rank','SoftRank']:
            for control in [MAIN,'Times9']:
                a,b=matrix(pts,arm),matrix(pts,control)
                samples=matrix(draws,arm)-matrix(draws,control)
                for j,m in enumerate(s.COLS):
                    d=(a-b)[:,j]
                    v,_=interval(d,samples[:,j],freq)
                    results.append(dict(arm=arm,control=control,band=band,metric=m,model=a[:,j].mean(),
                                    baseline=b[:,j].mean(),wins=(d>0 if j<2 else d<0).sum(),**v))
    df=pd.DataFrame(results)
    df.to_csv(OUT/'rank.csv',index=False)
    print(df[df.metric==s.COLS[0]].round(7).to_string(index=False))


if __name__=='__main__':run()
