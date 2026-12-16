"""Delete one vehicle at a time across all shared schedules and seeds."""
from score26 import *
from collections import defaultdict


def delete_one(ids,early,pairs,credit):
    # Strict time ordering excludes the diagonal, so row and column costs add.
    assert len(np.unique(ids))==len(ids)
    def cost(x):
        v=x.sum(0).astype(float)
        v[early]+=x.sum(1)
        return v
    n=pairs.sum()
    num=credit.sum()
    den=n-cost(pairs)
    assert den.min()>0
    return num/n,(num-cost(credit))/den-num/n


def run():
    data=s.cohorts()
    rows=[]
    point=defaultdict(list)
    influence=defaultdict(lambda:defaultdict(float))
    seen=defaultdict(set)
    failures=defaultdict(set)
    for i in SEEDS:
        for k in KEYS[1:]:
            d=data[k]
            r=old('Anchor',i,k,d)[1]
            m=(r==1)&(sc.band(d['n'])==1)
            l=(r==1)&(d['n']>=25)
            early,p=s.a.matrices(d['u'],d['event'])
            with patch.multiple(prev,ARMS=['Center',*ARMS],path=path):
                risk={a:predict(a,i,k,d)[0] for a in ['Shared','Routed','Center','Times9']}
            for group,a,b0 in [('all',r>=0,r>=0),('medium',m,m),('long',l,l),('mid_first',m,l),('long_first',l,m)]:
                pairs=p & a[early,None] & b0[None,:]
                cases=d['id'][early[pairs.any(1)]]
                seen[group].update(d['id'][a|b0])
                failures[group].update(cases)
                credits={arm:s.a.credit(v,early,pairs) for arm,v in risk.items()}
                for arm,ref in [('Shared','Center'),('Routed','Center'),('Shared','Times9')]:
                    key=(group,arm,ref)
                    value,delta=delete_one(d['id'],early,pairs,credits[arm]-credits[ref])
                    point[key].append(value)
                    for j,z in zip(d['id'],delta):
                        if z:influence[key][j]+=z
                    rows.append(dict(group=group,arm=arm,control=ref,seed=i,schedule=k,
                                     earlier=len(cases),pairs=pairs.sum(),delta=value))
    pd.DataFrame(rows).to_csv(OUT/'differences.csv',index=False)
    report=[]
    for key,v in point.items():
        g,arm,ref=key
        assert len(v)==18
        avg=np.mean(v)
        per=np.array(v).reshape(6,3).mean(0)
        for pop,ids in [('repairs',failures[g]),('all',seen[g])]:
            diffs=np.array([influence[key][j]/len(v) for j in ids])
            loo=avg+diffs
            report.append(dict(group=g,arm=arm,control=ref,population=pop,n=len(ids),delta=avg,
                          loo_min=loo.min(),loo_max=loo.max(),max_change=np.abs(diffs).max(),
                          sign_changes=(avg*loo<=0).sum(),**dict(zip(KEYS[1:],per))))
    pd.DataFrame(report).to_csv(OUT/'influence.csv',index=False)


if __name__=='__main__':run()
