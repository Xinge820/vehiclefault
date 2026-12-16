"""Equal-weight exchanges cancel a uniform expert advantage across groups."""
from score14 import (OUT,SEEDS,KEYS,raw,block,s,np,pd,predictions,losses,simultaneous)
from itertools import combinations
from collections import defaultdict
ARMS=['Parts','Balanced','Contrast','Timing']
PAIRS=list(combinations(range(3),2))


def exchange(loss,r,w):
    # Row j gives NLL for all adapters on vehicles actually sent to j.
    tables=[]
    for j in range(3):
        m=r==j
        tables.append(np.vstack([loss[m].mean(0),w@(loss*m[:,None])/(w@m.astype(float))[:,None]]))
    a=np.stack(tables,1)
    n=np.eye(3)[r]
    counts=np.vstack([n.mean(0),(w@n)/w.sum(1,keepdims=True)])
    full=(a*counts[:,:,None]).sum(1)
    own=(a.diagonal(axis1=1,axis2=2)*counts).sum(1)
    results={f'swap_{j}{l}':.5*(a[:,j,l]+a[:,l,j]-a[:,j,j]-a[:,l,l]) for j,l in PAIRS}
    results['swap_avg']=np.mean(list(results.values()),axis=0)
    results.update({f'force_{j}':full[:,j]-own for j in range(3)})
    results['matching']=(full*counts).sum(1)-own
    results['nll']=own
    return a[0],results


def run():
    data=s.cohorts()
    w=s.grid.paired_weights(data)
    rawrows,cmp=[],[]
    store=defaultdict(list)
    for k in KEYS[1:]:
        d=data[k]
        for arm in ARMS:
            for i in SEEDS:
                z,r=raw(arm,i,k,d)
                l=losses(z,d['u'],d['event'])
                m,t=exchange(l,r,w[k].astype(float))
                metrics,_=s.values(d,d['bands']['all'],predictions(z,r,d),None)
                rawrows.append(dict(arm=arm,seed=i,schedule=k,**dict(zip(s.COLS,metrics)),
                                    **{f'g{j}_e{a}':m[j,a] for j in range(3) for a in range(3)},
                                    **{name:val[0] for name,val in t.items()}))
                for name,value in t.items():store[arm,name].append(value)
    for (arm,name),xs in store.items():
        values=np.stack(xs).reshape(3,6,-1).mean(0)
        avg=values.mean(0)
        lo,hi=np.quantile(avg[1:],[.025,.975])
        cmp.append(dict(arm=arm,metric=name,estimate=avg[0],low=lo,high=hi,
                        positive=(values[:,0]>0).sum()))
    df=pd.DataFrame(cmp)
    df.to_csv(OUT/'exchange.csv',index=False)
    table=pd.DataFrame(rawrows)
    table.to_csv(OUT/'exchange_detail.csv',index=False)
    print(df[df.metric.isin(['swap_avg','force_0','matching'])].round(7).to_string(index=False))
    print(table.groupby('arm')[s.COLS+['nll']].mean().round(7))


if __name__=='__main__':run()
