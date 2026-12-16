"""Development-only accounting of cross-order differences. Never used at inference."""
from score18 import *
from itertools import product
from scipy.stats import rankdata


def mix(distribution,ordering):
    rank=rankdata(ordering)-1
    return np.interp(rank,np.arange(len(rank)),np.sort(distribution))


def attribute(g,ix,n,base,new):
    # Switch marginal distributions together to avoid comparing raw scores on unlike scales.
    def value(r):
        return np.array([s.a.credit(r,ix,p).sum()/p.sum() for p in g])
    values={}
    for dist,mrank,lrank in product(range(2),repeat=3):
        scores=(base,new)
        r=scores[dist].copy()
        for group,rank in [(1,mrank),(2,lrank)]:
            mask=band(n)==group
            r[mask]=mix(r[mask],scores[rank][mask])
        values[dist,mrank,lrank]=value(r)
    result={}
    for j,key in enumerate(['scale','medium_order','long_order']):
        delta=0.
        for k,v in values.items():
            if k[j]:continue
            other=list(k)
            other[j]=1
            delta+=(values[tuple(other)]-v)/(6 if sum(k)==1 else 3)
        result[key]=delta
    result['total']=value(new)-value(base)
    np.testing.assert_allclose(result['scale']+result['medium_order']+result['long_order'],result['total'],atol=1e-12)
    return result


def main():
    import fit18
    from reverse18 import EXTRA
    from strata18 import NAMES2
    from fold18 import MORE
    EXTRA=EXTRA+NAMES2+MORE
    rows=[]
    data=s.cohorts()
    with patch.object(fit18,'ARMS',ARMS+EXTRA):
        for i in SEEDS:
            for k in KEYS[1:]:
                d=data[k]
                m=load('Anchor',i,k,d)[1]==1
                n=d['n'][m]
                ix,g=masks(n,d['age'][m],d['u'][m],d['event'][m])
                scores={arm:predict(arm,i,k,d)[0][m] for arm in ['Times9','Anchor',*ARMS,*EXTRA]}
                for arm in ['Anchor',*ARMS,*EXTRA]:
                    ref='Times9' if arm=='Anchor' else 'Anchor'
                    y=attribute(g[:3],ix,n,scores[ref],scores[arm])
                    for j,name in enumerate(NAMES[:3]):
                        rows.append(dict(arm=arm,control=ref,seed=i,schedule=k,metric=name,
                                         **{a:b[j] for a,b in y.items()}))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'attribution.csv',index=False)
    print(tab.groupby(['arm','metric'])[['scale','medium_order','long_order','total']].mean().round(6))


if __name__=='__main__':main()
