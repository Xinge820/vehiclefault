"""Separate medium-only ranking, medium calibration, and long-history spillover."""
from score19 import *
from matched19 import EXTRA,load_extra
from collections import defaultdict


def assess(arms,loader,folder):
    data=sc.s.cohorts()
    weights=sc.s.grid.paired_weights(data)
    rows=[]
    store=defaultdict(list)
    for i in SEEDS:
        for k in KEYS[1:]:
            d=data[k]
            r=old('Anchor',i,k,d)[1]
            with patch.object(sc,'load',loader):
                pred={a:sc.predict(a,i,k,d) for a in [*REF,*arms]}
            for group,m in [('lower',(d['n']>=13)&(d['n']<=18)),('medium',band(d['n'])==1),
                            ('long',band(d['n'])==2)]:
                m=m&(r==1)
                h=d['hits'][m]
                u=d['u'][m]
                e=d['event'][m]
                w=weights[k][:,m].copy()
                ix,pairs=sc.s.a.matrices(u,e)
                def total(a):return ((w@a.T.astype('f'))*w[:,ix]).sum(1,dtype=float)
                den=total(pairs)
                for a,(risk,_,ibs) in pred.items():
                    c=sc.s.a.credit(risk[m],ix,pairs)
                    err=(-risk[m][h]-u[h])**2
                    shift=abs(risk[m]-pred['Anchor'][0][m])
                    with np.errstate(invalid='ignore',divide='ignore'):
                        draws=[total(c)/den,(w@ibs[m])/w.sum(1),
                               np.sqrt((w[:,h]@err)/w[:,h].sum(1))]
                    vals=dict(C=c.sum()/pairs.sum(),IBS=ibs[m].mean(),RMSE=np.sqrt(err.mean()))
                    rows.append(dict(seed=i,schedule=k,arm=a,group=group,n=m.sum(),events=h.sum(),
                                     pairs=pairs.sum(),shift=shift.mean(),p95=np.quantile(shift,.95),**vals))
                    for (key,val),q in zip(vals.items(),draws):
                        store[group,a,key].append(np.r_[val,q])
    pd.DataFrame(rows).to_csv(folder/'audit.csv',index=False)
    rows=[]
    for group,a,key in store:
        if a in REF:continue
        for base in REF:
            d=np.subtract(store[group,a,key],store[group,base,key]).reshape(6,3,-1).mean(1)
            v=d[:,0]
            val=d.mean(0)[1:]
            val=val[np.isfinite(val)]
            lo,hi=np.quantile(val,[.025,.975])
            rows.append(dict(group=group,arm=a,control=base,metric=key,delta=v.mean(),wins=np.sum(v>0 if key=='C' else v<0),
                             draws=len(val),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(folder/'audit_paired.csv',index=False)


if __name__=='__main__':
    assess(ARMS,load,OUT)
    assess(EXTRA,load_extra,OUT/'matched')
