"""Exploratory paired difference in auxiliary effects between architectures."""
from score26 import *
from collections import defaultdict


def run():
    cohorts=s.cohorts()
    weights=s.grid.paired_weights(cohorts)
    methods=['TimesPlain','TimesAux','Center','Shared','Routed']
    store=defaultdict(list)
    shifts=[]
    for k in KEYS[1:]:
        d=cohorts[k]
        W=weights[k]
        for i in SEEDS:
            with patch.multiple(prev,ARMS=['Center',*ARMS],path=path):
                risk={a:predict(a,i,k,d)[0] for a in methods}
            r=old('Anchor',i,k,d)[1]
            mid=(r==1)&(sc.band(d['n'])==1)
            long=(r==1)&(d['n']>=25)
            for group,m in [('medium',mid),('long',long)]:
                for a,ref in [('Shared','Center'),('Routed','Center'),('TimesAux','TimesPlain')]:
                    for tag,mask in [('all',m),('repair',m&d['hits']),('known120',m&(d['u']>=120)&~d['hits'])]:
                        dt=(risk[ref]-risk[a])[mask]
                        shifts.append(dict(seed=i,schedule=k,group=group,subset=tag,arm=a,n=len(dt),
                                           mean=dt.mean(),later=(dt>0).mean()))
            ix,p=s.a.matrices(d['u'],d['event'])
            for name,a,b0 in [('all',r>=0,r>=0),('within_m',mid,mid),('within_l',long,long),
                              ('mid_first',mid,long),('long_first',long,mid)]:
                cols=np.where(b0)[0]
                early=ix[a[ix]]
                part=p[a[ix]][:,cols]
                w=W[:,cols].copy()
                v=W[:,early].copy()
                def total(x):return ((w@x.T.astype('f'))*v).sum(1,dtype=float)
                den=total(part)
                for model,t in risk.items():
                    dif=t[early,None]-t[None,cols]
                    c=part*((dif>0)+.5*(dif==0))
                    with np.errstate(divide='ignore',invalid='ignore'):
                        store[model,name].append(np.r_[c.sum()/part.sum(),total(c)/den])
    out=[]
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    for name in ['all','within_m','within_l','mid_first','long_first']:
        def get(a):return np.stack(store[a,name]).reshape(3,6,-1).mean(0)
        t=get('TimesAux')-get('TimesPlain')
        for label,diff in [('TimesAux - TimesPlain',t),('Shared effect - Times effect',get('Shared')-get('Center')-t),
                           ('Routed effect - Times effect',get('Routed')-get('Center')-t)]:
            valid=np.isfinite(diff[:,1:]).all(0)
            stats,_=interval(diff[:,0],diff[:,1:][:,valid],freq[valid])
            out.append(dict(metric=name,contrast=label,draws=valid.sum(),wins=(diff[:,0]>0).sum(),**stats))
    pd.DataFrame(out).to_csv(OUT/'interaction.csv',index=False)
    pd.DataFrame(shifts).to_csv(OUT/'timing.csv',index=False)


if __name__=='__main__':run()
