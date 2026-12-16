"""Fixed B22 interventions, without refitting or rerouting."""
from base22 import *
from collections import defaultdict
import time
MODES=['Original','Off','Shuffle','ModSwap','FlatGate']


def main(candidate,wait):
    data=sc.s.cohorts()
    W=sc.s.grid.paired_weights(data)
    rows=[]
    store=defaultdict(list)
    for i in SEEDS:
        for k in KEYS[1:]:
            path=ROOT/f'fixed/{candidate}/run{i}/{k}.npz'
            if wait:
                for _ in range(480):
                    p=OUT/'gates.csv'
                    if p.exists() and p.stat().st_size:
                        g=pd.read_csv(p)
                        if ((g.arm==candidate)&(g.seed==i)).sum()==3:break
                    time.sleep(1)
            d=data[k]
            r=old('Anchor',i,k,d)[1]
            with np.load(ROOT/f'runs/{candidate}/run{i}/{k}.npz') as record:
                z,actual=record['forced'],record['router']
            with np.load(path) as q:
                for key in ['id','age']:np.testing.assert_array_equal(q[key],d[key])
                np.testing.assert_array_equal(actual,q['router'])
                np.testing.assert_array_equal(z[np.arange(len(r)),actual],q['Original'])
                pred={a:sc.predictions(q[a].astype(float)[:,None],np.zeros_like(r),d) for a in MODES}
            for group,m in [('all',r>=0),('medium',(r==1)&(sc.band(d['n'])==1)),
                            ('long',(r==1)&(d['n']>=25))]:
                u,h=d['u'][m],d['hits'][m]
                w=W[k][:,m].copy()
                ix,p=sc.s.a.matrices(u,d['event'][m])
                def total(a):return ((w@a.T.astype('f'))*w[:,ix]).sum(1,dtype=float)
                den=total(p)
                base=pred['Original'][0][m]
                base_credit=sc.s.a.credit(base,ix,p)
                for arm,(neg,_,ibs) in pred.items():
                    a=neg[m]
                    c=sc.s.a.credit(a,ix,p)
                    diff=abs(a-base)
                    err=(-a[h]-u[h])**2
                    vals=dict(C=c.sum()/p.sum(),IBS=ibs[m].mean(),RMSE=np.sqrt(err.mean()))
                    rows.append(dict(seed=i,schedule=k,group=group,arm=arm,n=len(a),events=h.sum(),
                                     shift=diff.mean(),p95=np.quantile(diff,.95),
                                     changed=(c!=base_credit).sum()/p.sum(),**vals))
                    with np.errstate(invalid='ignore',divide='ignore'):
                        draws=[total(c)/den,(w@ibs[m])/w.sum(1),np.sqrt((w[:,h]@err)/w[:,h].sum(1))]
                    for (metric,value),draw in zip(vals.items(),draws):
                        store[group,arm,metric].append(np.r_[value,draw])
        print('Checked',i,flush=True)
    report=[]
    for group,arm,metric in store:
        if arm=='Original':continue
        def get(a):return np.stack(store[group,a,metric]).reshape(6,3,-1).mean(1)
        a,b0=get(arm),get('Original')
        v=a-b0
        draw=v[:,1:].mean(0)
        val=draw[np.isfinite(draw)]
        lo,hi=np.quantile(val,[.025,.975])
        report.append(dict(group=group,arm=arm,metric=metric,model=a[:,0].mean(),reference=b0[:,0].mean(),
                           delta=v[:,0].mean(),wins=(v[:,0]>0 if metric=='C' else v[:,0]<0).sum(),
                           draws=len(val),low=lo,high=hi))
    return [pd.DataFrame(t).assign(candidate=candidate) for t in (rows,report)]


if __name__=='__main__':
    result=[main(a,'--wait' in sys.argv) for a in ARMS]
    for name,tables in zip(['fixed','fixed_paired'],zip(*result)):
        pd.concat(tables,ignore_index=True).to_csv(OUT/(name+'.csv'),index=False)
