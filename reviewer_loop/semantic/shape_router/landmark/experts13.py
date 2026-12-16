"""Fixed-model assignments, conditional on the learned upstream representation."""
from data13 import HERE,KEYS,np,pd,block
from diagnose13 import SEEDS


def losses(z,u,event):
    edges=np.arange(12,121,12)
    hit=(np.searchsorted(edges,u)[:,None]==np.arange(10))&event[:,None]
    known=(u[:,None]>=edges)&~hit
    z=z.astype(float)
    return (np.logaddexp(0.,z)*known[:,None,:]+np.logaddexp(0.,-z)*hit[:,None,:]).sum(2)


def matching(loss,route,target,w):
    """Expected NLL under count-preserving permutations minus actual NLL."""
    res=[]
    for strata in (np.zeros_like(target),target):
        gain=np.zeros(len(w)+1)
        for j in np.unique(strata):
            keep=strata==j
            assigned=np.eye(3)[route[keep]]
            values=loss[keep]
            actual=(assigned*values).sum(1)
            group=w[:,keep]
            counts=group@assigned
            # Recompute expert shares in every resample of the same vehicles.
            freq=counts/counts.sum(1,keepdims=True).clip(1)
            gain[0]+=assigned.mean(0)@values.sum(0)-actual.sum()
            gain[1:]+=((group@values)*freq).sum(1)-group@actual
        res.append(gain/np.r_[len(route),w.sum(1)])
    return np.stack(res)


def matrix(arm,seeds,data,weights):
    table,contrasts=[],[]
    results={}
    matched=[]
    for k,d in data.items():
        w=weights[k]
        points={}
        schedule=[]
        for i in seeds:
            with np.load(HERE/'forced'/arm/f'run{i}'/(k+'.npz')) as f:
                for j in ('id','age'):
                    np.testing.assert_array_equal(f[j],d[j])
                loss=losses(f['forced'],d['u'],d['event'])
                route=f['router'].reshape(-1)
                target=f['target']
            row=np.arange(len(route))
            actual=loss[row,route]
            other=(loss.sum(1)-actual)/2
            teacher=loss[row,target]
            schedule.append(matching(loss,route,target,w))
            for j in range(3):
                keep=route==j
                means=loss[keep].mean(0)
                table.append(dict(arm=arm,seed=i,schedule=k,expert=j,n=int(keep.sum()),
                                  E0=means[0],E1=means[1],E2=means[2]))
            for ref,alt in [('other_mean',other),('rule',teacher)]:
                for group in ([-1,0,1,2] if ref=='other_mean' else [-1]):
                    keep=route==group if group>=0 else np.ones(len(row),bool)
                    v=(actual-alt)*keep
                    points.setdefault((group,ref),[]).append(np.r_[v.sum()/keep.sum(),(w@v)/(w@keep.astype(float))])
        matched.append(np.stack(schedule))
        for key,items in points.items():
            results.setdefault(key,[]).append(np.stack(items))
    for (group,ref),items in results.items():
        per_seed=np.mean(items,axis=0)
        diff=per_seed.mean(axis=0)
        lo,hi=np.quantile(diff[1:],[.025,.975])
        contrasts.append(dict(arm=arm,expert=group,control=ref,seeds=len(seeds),
                              wins=(per_seed[:,0]<0).sum(),delta=diff[0],low=lo,high=hi))
    return table,contrasts,np.mean(matched,axis=0)


def run():
    data={k:block(k) for k in KEYS[1:]}
    ids=np.unique(np.concatenate([block(k)['id'] for k in KEYS]))
    samples=np.random.default_rng(420).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000)
    weights={k:samples[:,np.searchsorted(ids,d['id'])].astype('d') for k,d in data.items()}
    summary,details,matched=[],[],{}
    for arm,seeds in [('Parts',SEEDS),('Other',SEEDS[:3])]:
        t,c,matched[arm]=matrix(arm,seeds,data,weights)
        summary.extend(c)
        details.extend(t)
    folder=HERE/'reports'
    folder.mkdir(exist_ok=True)
    pd.DataFrame(details).to_csv(folder/'expert_matrix.csv',index=False)
    df=pd.DataFrame(summary)
    df.to_csv(folder/'experts.csv',index=False)
    print(df.round(7).to_string(index=False))
    rows=[]
    for name,m in [('Parts',matched['Parts']),('Other',matched['Other']),
                   ('Parts_first3',matched['Parts'][:3]),
                   ('Parts_minus_Other',matched['Parts'][:3]-matched['Other'])]:
        for j,perm in enumerate(['all','within_teacher']):
            v=m[:,j].mean(0)
            lo,hi=np.quantile(v[1:],[.025,.975])
            rows.append(dict(arm=name,permutation=perm,seeds=len(m),wins=(m[:,j,0]>0).sum(),
                             gain=v[0],low=lo,high=hi))
    frame=pd.DataFrame(rows)
    frame.to_csv(folder/'matching.csv',index=False)
    print(frame.round(7).to_string(index=False))


if __name__=='__main__':
    run()
