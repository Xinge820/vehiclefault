"""Audit routed NLL on training and shifted schedules. No outcome-based routing."""
from score14 import (BASE,OUT,TRAIN,KEYS,SEEDS,FIRST,ARMS,CANDIDATE,EXTRA,raw,
                     block,targets,np,pd,s,losses,expit,matching)
from collections import defaultdict


def masks(k,d):
    with np.load(BASE/f'inputs/parts_{k}.npz') as f:
        for key in ['age','id']:
            np.testing.assert_array_equal(d[key],f[key])
        missing=f['x'][:,-1]>0
        teacher=f['y']
    n=d['valid'].sum(1)
    hit=d['event']&(d['u']<=120)
    return dict(all=n>0,missing=missing,valid=~missing,short=n<=12,middle=(n>12)&(n<=24),
                long=n>24,repair=hit,other=~hit),teacher


def vectors(z,r,d):
    hit,known=targets(d['u'],d['event'])
    observed=known&~hit
    good=(np.logaddexp(0.,z)*observed[:,None,:]).sum(2)
    fail=(np.logaddexp(0.,-z)*hit[:,None,:]).sum(2)
    loss=fail+good
    np.testing.assert_allclose(loss,losses(z,d['u'],d['event']),atol=1e-12)
    risk=1-np.exp(-np.logaddexp(0.,z).sum(2))
    row=np.arange(len(z))
    actual=loss[row,r]
    def gap(mat):
        return 1.5*(mat[row,r]-mat.mean(1))
    return dict(nll=actual,gap=gap(loss),failure=gap(fail),survived=gap(good),
                risk=risk[row,r],risk_gap=gap(risk),expected=(expit(z[row,r])*known).sum(1),
                repairs=hit.sum(1)),loss


def summarize(blocks):
    rows=[]
    for (arm,scope,metric),v in blocks.items():
        contrasts=['zero']
        if arm==CANDIDATE:
            contrasts+=['Parts','Tied','Mean','Joint']
        for control in contrasts:
            delta=np.stack(v)
            if control!='zero':
                delta=delta-np.stack(blocks[control,scope,metric])
            assert delta.shape==(18,1001)
            seeds=delta.reshape(3,6,-1).mean(0)
            stat=seeds.mean(0)
            low,high=np.quantile(stat[1:],[.025,.975])
            rows.append(dict(arm=arm,scope=scope,metric=metric,control=control,
                             delta=stat[0],low=low,high=high,negative=(seeds[:,0]<0).sum(),
                             positive=(seeds[:,0]>0).sum(),sd=seeds[:,0].std(ddof=1)))
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(exist_ok=True)
    weights=s.grid.paired_weights({k:block(k) for k in KEYS})
    blocks=defaultdict(list)
    groups,matrices,match=[],[],[]
    for k in TRAIN+KEYS[1:]:
        d=block(k,True)
        subsets,teacher=masks(k,d)
        boot=k in KEYS
        if boot:
            w=weights[k].astype(float)
        for i in SEEDS:
            arms=['Parts',*ARMS]+(EXTRA if i in FIRST and boot else [])
            for arm in arms:
                z,r=raw(arm,i,k,d)
                stats,loss=vectors(z,r,d)
                key=dict(schedule=k,arm=arm,seed=i)
                actual=stats['nll']
                labels=np.eye(3)[r]
                value=loss.mean(0)@labels.mean(0)-actual.mean()
                rule=actual-loss[np.arange(len(r)),teacher]
                match.append(dict(**key,match=value,rule=rule.mean(),agreement=(r==teacher).mean()))
                paired=boot and arm not in EXTRA
                if paired:
                    g=matching(loss,r,teacher,w)
                    np.testing.assert_allclose(g[0,0],value,atol=1e-12)
                    for name,t in [('matching',g[0]),('within_teacher',g[1])]:
                        blocks[arm,'all',name].append(t)
                    blocks[arm,'all','minus_rule'].append(np.r_[rule.mean(),(w@rule)/w.sum(1)])
                for j in [-1,0,1,2]:
                    selected=r==j if j>=0 else r>=0
                    scope='all' if j<0 else f'E{j}'
                    if j>=0:
                        matrices.append(dict(**key,expert=j,n=selected.sum(),
                                             **dict(zip(['E0','E1','E2'],loss[selected].mean(0)))))
                    for name,mask in subsets.items():
                        if name!='all' and not (j==0 and arm in ['Parts',CANDIDATE]):
                            continue
                        keep=mask&selected
                        assert keep.any()
                        groups.append(dict(**key,scope=scope,subset=name,n=keep.sum(),
                                           **{m:x[keep].mean() for m,x in stats.items()}))
                    if paired:
                        cols=['nll','gap','failure','survived','risk_gap']
                        x=np.stack([stats[m] for m in cols],axis=1)
                        vals=np.vstack([x[selected].mean(0),w@(x*selected[:,None])/(w@selected.astype(float))[:,None]])
                        for name,t in zip(cols,vals.T):blocks[arm,scope,name].append(t)
        print('Checked',k,flush=True)
    out=summarize(blocks)
    old=pd.read_csv(BASE/'reports/experts.csv')
    for j in range(3):
        a=out[(out.arm=='Parts')&(out.scope==f'E{j}')&(out.metric=='gap')].iloc[0]
        b=old[(old.arm=='Parts')&(old.expert==j)].iloc[0]
        np.testing.assert_allclose(a[['delta','low','high']].astype(float),b[['delta','low','high']].astype(float),atol=1e-12)
    for name,t in [('diagnosis',groups),('matrix',matrices),('match',match),('effects',out)]:
        pd.DataFrame(t).to_csv(OUT/(name+'.csv'),index=False)
    print(out[(out.arm==CANDIDATE)&out.scope.isin(['E0','all'])&out.metric.isin(['gap','matching','nll'])].round(7).to_string(index=False))


if __name__=='__main__':run()
