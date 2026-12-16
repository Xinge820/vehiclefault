"""Post hoc group averages. Distinguish earlier forecasts from improved ranking."""
from score23 import *


def report():
    data=s.cohorts()
    rows=[]
    with patch.multiple(prev,ARMS=['Plain','FiLM',*ARMS],path=path):
        for i in SEEDS:
            for k in KEYS[1:]:
                d=data[k]
                e1=load('Anchor',i,k,d)[1]==1
                for arm,ref in [('Rank','Plain'),('RankFiLM','FiLM')]:
                    base=-predict(ref,i,k,d)[0]
                    mu=-predict(arm,i,k,d)[0]
                    for name,mask in [('all',e1|~e1),('medium',e1&(sc.band(d['n'])==1)),
                                      ('long',e1&(d['n']>=25))]:
                        hits=mask&d['hits']
                        known=mask&~d['hits']&(d['u']>=120)
                        shift=mu-base
                        rows.append(dict(seed=i,schedule=k,arm=arm,group=name,
                            n=mask.sum(),events=hits.sum(),known_free=known.sum(),
                            earlier=(shift[mask]<0).mean(),average=shift[mask].mean(),
                            hit_shift=shift[hits].mean(),free_shift=shift[known].mean(),
                            before=np.sqrt(np.mean((base[hits]-d['u'][hits])**2)),
                            after=np.sqrt(np.mean((mu[hits]-d['u'][hits])**2))))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'timing.csv',index=False)
    print(t.groupby(['arm','group']).mean(numeric_only=True).round(5).to_string())


if __name__=='__main__':report()
