"""Evaluate specialization on fixed pre-training groups, not the centered weights."""
from base25 import *
from collections import defaultdict
from experts13 import losses
import time

STAGES=['Anchor','Plain','Slow','Frozen','Init','Center']


def path(stage,i,k):
    if stage in ['Anchor','Plain']:
        return ROOT.parent/f'shared_base/runs/{stage}/run{i}/{k}.npz'
    if stage=='Init':return ROOT/f'runs/Center/run{i}/initial_{k}.npz'
    return ROOT/f'runs/{stage}/run{i}/{k}.npz'


def run(wait):
    data=sc.s.cohorts()
    W=sc.s.grid.paired_weights(data)
    rows=[]
    cache=defaultdict(list)
    for i in SEEDS:
        if wait:
            for _ in range(900):
                if (ROOT/f'runs/Center/run{i}/verified.json').exists():break
                time.sleep(1)
        for k in KEYS[1:]:
            d=data[k]
            r=old('Anchor',i,k,d)[1]
            for stage in STAGES:
                with np.load(path(stage,i,k)) as q:
                    for key in ['id','age']:np.testing.assert_array_equal(q[key],d[key])
                    z=q['forced'].astype(float)
                    selected=q['router']
                    loss=losses(z,d['u'],d['event'])
                risk={j:sc.predictions(z,np.full(len(r),j),d)[0] for j in range(3)}
                actual=sc.predictions(z,selected,d)[0]
                both=[]
                for name,m in [('E1',r==1),('E2',r==2),('medium',(r==1)&(sc.band(d['n'])==1)),
                               ('long',(r==1)&(d['n']>=25)),('E0',r==0)]:
                    expert=2 if name=='E2' else (0 if name=='E0' else 1)
                    u,e=d['u'][m],d['event'][m]
                    c=lambda a:sc.s.a.simple(a[m],u,e)
                    row=dict(stage=stage,seed=i,schedule=k,group=name,n=m.sum(),repairs=d['hits'][m].sum(),
                             actual_C=c(actual),matched=(selected[m]==expert).sum())
                    for j in range(3):
                        row[f'nll{j}']=loss[m,j].mean()
                        row[f'C{j}']=c(risk[j])
                    rows.append(row)
                    if expert==0:continue
                    w=W[k][:,m].copy()
                    def weighted(values):
                        return np.r_[values.mean(),(w@values)/w.sum(1)]
                    penalty=weighted(loss[m,3-expert]-loss[m,expert])
                    cache[stage,name].append(penalty)
                    if name in ('E1','E2'):both.append(penalty)
                cache[stage,'balanced'].append(np.mean(both,axis=0))
        print('Compared',i,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'forced.csv',index=False)
    scores=[]
    for (stage,group),items in cache.items():
        def get(st):return np.stack(cache[st,group]).reshape(6,3,-1).mean(1)
        for ref in (['Zero'] if stage=='Plain' else ['Zero','Plain']):
            v=get(stage)
            if ref!='Zero':v=v-get(ref)
            low,high=np.quantile(v[:,1:].mean(0),[.025,.975])
            scores.append(dict(stage=stage,group=group,control=ref,delta=v[:,0].mean(),low=low,high=high,
                               wins=(v[:,0]>0).sum()))
    pd.DataFrame(scores).to_csv(OUT/'specialty.csv',index=False)


if __name__=='__main__':run('--wait' in sys.argv)
