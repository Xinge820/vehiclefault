"""Exact decomposition of three forced-expert logit increments around the Base."""
from base24 import *


def components(z,base):
    updates=z-base[:,None,:]
    common=updates.mean(axis=1,keepdims=True)
    private=updates-common
    total=np.mean(updates**2)
    shared=np.mean(common**2)
    specific=np.mean(private**2)
    np.testing.assert_allclose(shared+specific,total,atol=1.e-12)
    return dict(total=total,shared=shared,specific=specific,fraction=shared/total if total else np.nan)


def main():
    rows=[]
    for i in SEEDS:
        for k,d in sc.s.cohorts().items():
            if k not in KEYS[1:]:continue
            r=old('Anchor',i,k,d)[1]
            for arm in ['Anchor','Plain','BaseAux']:
                with np.load(ROOT/f'runs/{arm}/run{i}/{k}.npz') as q:
                    for key in ['id','age']:np.testing.assert_array_equal(q[key],d[key])
                    z,base=q['forced'].astype(float),q['base'].astype(float)
                for name,m in [('all',r>=0),('medium',(r==1)&(sc.band(d['n'])==1)),
                               ('long',(r==1)&(d['n']>=25))]:
                    rows.append(dict(stage=arm,seed=i,schedule=k,group=name,**components(z[m],base[m])))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'common.csv',index=False)
    print(t.groupby(['stage','group']).fraction.mean().round(6))


if __name__=='__main__':main()
