"""Same-car base, mean expert logit and actual Top-1, using pre-update E1 groups."""
from base26 import *
from collections import defaultdict
from experts13 import losses
import time
from common24 import components

STAGES=['Anchor','Center',*ARMS]
CONTRASTS=[('Center','Anchor'),('Shared','Center'),('Routed','Center'),('Routed','Shared')]
MODES=['Base','Mean','Full']


def read_predictions(stage,i,k,d,stats,masks):
    root=ROOT if stage in ARMS else ROOT.parent/('base_rate' if stage=='Center' else 'shared_base')
    with np.load(root/f'runs/{stage}/run{i}/{k}.npz') as q:
        for key in ['id','age']:np.testing.assert_array_equal(q[key],d[key])
        z=q['forced'].astype(float)
        r=q['router']
        values=np.stack([q['base'],z.mean(1),z[np.arange(len(r)),r]],axis=1)
        for name in ('all','medium','long'):
            m=masks[name]
            stats.append(dict(seed=i,schedule=k,group=name,stage=stage,
                              **components(z[m],values[m,0])))
        ll=losses(values,d['u'],d['event'])
        return {mode:(*sc.predictions(values,np.full(len(r),j),d),ll[:,j])
                for j,mode in enumerate(MODES)}


def main(wait):
    data=sc.s.cohorts()
    W=sc.s.grid.paired_weights(data)
    rows,stats=[],[]
    results=defaultdict(list)
    for i in SEEDS:
        if wait:
            for _ in range(360):
                if (ROOT/f'runs/Routed/run{i}/verified.json').exists():break
                time.sleep(1)
        for k in KEYS[1:]:
            d=data[k]
            r=old('Anchor',i,k,d)[1]
            masks={'all':r>=0,'medium':(r==1)&(sc.band(d['n'])==1),'long':(r==1)&(d['n']>=25)}
            masks.update({f'E{j}':r==j for j in range(3)})
            pred={stage:read_predictions(stage,i,k,d,stats,masks) for stage in STAGES}
            for group,m in masks.items():
                w=W[k][:,m].copy()
                u,h=d['u'][m],d['hits'][m]
                ix,p=sc.s.a.matrices(u,d['event'][m])
                def total(a):return ((w@a.T.astype('f'))*w[:,ix]).sum(1,dtype=float)
                den=total(p)
                for stage,outputs in pred.items():
                    for mode,(risk,_,ibs,nll) in outputs.items():
                        c=sc.s.a.credit(risk[m],ix,p)
                        err=(-risk[m][h]-u[h])**2
                        vals=dict(C=c.sum()/p.sum(),IBS=ibs[m].mean(),RMSE=np.sqrt(err.mean()),NLL=nll[m].mean())
                        rows.append(dict(seed=i,schedule=k,group=group,stage=stage,mode=mode,n=m.sum(),
                            events=h.sum(),shift=abs(risk[m]-outputs['Base'][0][m]).mean(),**vals))
                        with np.errstate(invalid='ignore',divide='ignore'):
                            samples=[total(c)/den,(w@ibs[m])/w.sum(1),np.sqrt((w[:,h]@err)/w[:,h].sum(1)),
                                     (w@nll[m])/w.sum(1)]
                        for (name,val),draw in zip(vals.items(),samples):
                            results[group,name,stage,mode].append(np.r_[val,draw])
        pd.DataFrame(rows).to_csv(OUT/'paths.csv',index=False)
        print('Checked',i,flush=True)
    pd.DataFrame(stats).to_csv(OUT/'common.csv',index=False)
    paired=[]
    comparisons=[(s,a,s,b0) for s in STAGES for a,b0 in [('Full','Base'),('Mean','Base'),('Full','Mean')]]
    comparisons.extend((s,m,r0,m) for s,r0 in CONTRASTS for m in MODES)
    for group in masks:
        for name in vals:
            def get(stage,mode):return np.stack(results[group,name,stage,mode]).reshape(6,3,-1).mean(1)
            for stage,a,ref,b0 in comparisons:
                v=get(stage,a)-get(ref,b0)
                draws=v[:,1:].mean(0)
                valid=draws[np.isfinite(draws)]
                lo,hi=np.quantile(valid,[.025,.975])
                paired.append(dict(group=group,metric=name,stage=stage,mode=a,ref=ref,control=b0,
                    delta=v[:,0].mean(),wins=(v[:,0]>0 if name=='C' else v[:,0]<0).sum(),
                    low=lo,high=hi,draws=len(valid)))
    pd.DataFrame(paired).to_csv(OUT/'paths_paired.csv',index=False)


if __name__=='__main__':main('--wait' in sys.argv)
