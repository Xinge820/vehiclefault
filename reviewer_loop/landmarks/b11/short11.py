"""Small-sample checks for both-short pairs and the observed high-loss stratum."""
import numpy as np
import pandas as pd
from audit11 import HERE,KEYS,cohorts,curves,across,gap_ci
from explain11 import omit


def short_only(d):
    mask=d['bands']['short']
    return {k:v[mask] for k,v in d.items() if isinstance(v,np.ndarray)}


def run(folder,readers):
    full=cohorts()
    data={k:short_only(d) for k,d in full.items()}
    # Same bootstrap universe as the full analysis, including cars with no short visit.
    ids=np.unique(np.concatenate([d['id'] for d in full.values()]))
    def read(arm):
        def subset(s,k,d):
            m=full[k]['bands']['short']
            v=readers[arm](s,k,full[k])
            return v[m]
        return subset
    z={k:across(k,d,ids,{arm:read(arm) for arm in readers}) for k,d in data.items()}
    g=gap_ci(data,z,ids).merge(omit(z,ids),on='schedule',how='left',suffixes=('','_drop'))
    g.to_csv(folder/'short.csv',index=False)
    rows=[]
    for k in KEYS[1:]:
        x=z[k]
        i=x['first']
        gap=x['gap'].mean(0)
        d=data[k]
        for mask_name,mask in [('all',d['n']>0),('early',d['age']<135.2),
                               ('late',d['u']>80),('full_patch',d['n']%4==0)]:
            m=mask[i]
            if not m.any():
                continue
            ix=np.unique(i[m])
            row=dict(schedule=k,group=mask_name,first=len(ix),pairs=m.sum(),
                     delta=gap[m].mean(),contribution=gap[m].sum()/len(gap),
                     positive_first=(np.bincount(i[m],weights=gap[m])>0).sum(),
                     overlap1=len(np.intersect1d(x['pair'][m],z['shift1']['pair'])),
                     shared_first1=len(np.intersect1d(x['rank'][ix],z['shift1']['rank'][z['shift1']['first']])))
            rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'short_groups.csv',index=False)
    print(g.iloc[:4][['schedule','delta','wins','low','high','low_drop','high_drop']].round(5))
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__=='__main__':
    run(HERE/'audit',{arm:lambda s,k,d,arm=arm:curves(arm,s,k,d)[0] for arm in ['Coord','Times9']})
