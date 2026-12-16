"""Locate the observed-bin and event-bin contributions to choosing E1 or E2."""
from common15 import *
from score14 import raw


def decompose(z,r,d,k,i,arm):
    hit,known=targets(d['u'],d['event'])
    free=known&~hit
    events=np.logaddexp(0.,-z)*hit[:,None,:]
    noevents=np.logaddexp(0.,z)*free[:,None,:]
    lengths=d['valid'].sum(1)
    bands=dict(all=r>=0,short=lengths<=12,middle=(lengths>12)&(lengths<=24),long=lengths>24)
    for j in range(3):
        for band,sub in bands.items():
            keep=sub&(r==j)
            for control in ['E0','E1','E2','others']:
                if control==f'E{j}':continue
                def gap(x):
                    return (x[:,j]-x[:,int(control[-1])]) if control!='others' else 1.5*(x[:,j]-x.mean(1))
                a=gap(events[keep]).mean(0)
                h=gap(noevents[keep]).mean(0)
                for name,g in [('all',slice(0,10)),('1-36',slice(0,3)),('37-84',slice(3,7)),('85-120',slice(7,10))]:
                    yield dict(arm=arm,seed=i,schedule=k,expert=j,band=band,control=control,period=name,
                               n=keep.sum(),events=hit[keep,g].sum(),known=known[keep,g].sum(),
                               event_gap=a[g].sum(),survival_gap=h[g].sum(),gap=(a[g]+h[g]).sum())


def run(arm='Balanced'):
    rows=[]
    for k in TRAIN+KEYS[1:]:
        d=block(k,True)
        for i in SEEDS:
            if arm=='Balanced':
                z,r=raw(arm,i,k,d)
            else:
                from fit15 import load_forced
                z,r=load_forced(arm,i,k,d)
            rows.extend(decompose(z,r,d,k,i,arm))
    OUT.mkdir(exist_ok=True)
    t=pd.DataFrame(rows)
    t['split']=t.schedule.str[:5]
    tab=t.groupby(['split','expert','band','control','period'],as_index=False)[
        ['n','events','known','event_gap','survival_gap','gap']].mean()
    tab.to_csv(OUT/f'bins_{arm}.csv',index=False)
    t=t[(t.band=='all')&(t.period=='all')]
    t.to_csv(OUT/f'gaps_{arm}.csv',index=False)
    print(tab[(tab.control=='others')&(tab.expert!=0)&(tab.split=='shift')&
              ((tab.band=='all')|(tab.period=='all'))].round(6).to_string(index=False))


if __name__=='__main__':run()
