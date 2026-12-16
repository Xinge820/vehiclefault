"""Keep all E1 denominators fixed to the original Anchor routes."""
from base20 import *
import time
from experts13 import losses


def path(arm,i):
    return ROOT/'runs'/arm/f'run{i}'


def load(arm,i,k,d):
    if arm not in ARMS:return old(arm,i,k,d)
    root=path(arm,i)
    if not (root/'verified.json').exists():raise FileNotFoundError(root)
    with np.load(root/(k+'.npz')) as q:
        for j in ['id','age']:np.testing.assert_array_equal(q[j],d[j])
        return q['forced'].astype(float),q['router']


def collect():
    rows,updates,grads,flow,dispatch=[],[],[],[],[]
    data=sc.s.cohorts()
    for i in SEEDS:
        for arm in ARMS:
            p=path(arm,i)
            info=json.loads((p/'verified.json').read_text())
            assert info['arm']==arm and i==info['seed'] and info['source']==digest(source(i))
            rows.append(info)
            updates.append(pd.read_csv(p/'updates.csv'))
            g=pd.read_csv(p/'gradient.csv')
            g['conflict']=g.cos_rest<0
            g['opposed']=g.before<0
            g['after']=g.candidate if arm=='Align' else g.before
            g['opposed_after']=g.after<0
            g['long_conflict']=g.cos_long<0
            grads.append(g)
        for key in ['initial','orders','weight','sha','source']:
            if key=='orders' and 'Spread' in ARMS:continue
            assert rows[-2][key]==rows[-1][key]
        for k in KEYS[1:]:
            d=data[k]
            r0=load('Anchor',i,k,d)[1]
            with np.load(path('Plain',i)/(k+'.npz')) as v:teacher=v['target']
            for a in ['Anchor',*ARMS]:
                z,r=load(a,i,k,d)
                ell=losses(z,d['u'],d['event'])
                actual=ell[np.arange(len(r)),r]
                rule=ell[np.arange(len(r)),teacher]
                for j in range(3):
                    for l in range(3):
                        flow.append(dict(arm=a,seed=i,schedule=k,expert=j,reference=l,
                          from_anchor=((r==j)&(r0==l)).sum(),from_teacher=((r==j)&(teacher==l)).sum()))
                    m=r==j
                    dispatch.append(dict(arm=a,seed=i,schedule=k,expert=j,n=m.sum(),
                         repairs=d['hits'][m].sum(),rule_delta=(rule[m]-actual[m]).mean(),
                         **{f'forced{l}':ell[m,l].mean() for l in range(3)}))
    g=pd.concat(grads,ignore_index=True)
    for name,table in [('verified',pd.DataFrame(rows)),('updates',pd.concat(updates)),
                       ('routes',pd.DataFrame(flow)),('dispatch',pd.DataFrame(dispatch)),
                       ('gradient',g),('blocks',g.groupby(['seed','arm','layer'],as_index=False).mean(numeric_only=True))]:
        table.to_csv(OUT/(name+'.csv'),index=False)


def run(wait=False):
    def ready(arm,i,k,d):
        if wait and arm in ARMS:
            for _ in range(240):
                if (path(arm,i)/'verified.json').exists():break
                time.sleep(1)
        return load(arm,i,k,d)
    with patch.multiple(sc,load=ready,OUT=OUT,ARMS=['Align'],MAIN='Align',
                        REF=['Times9','Anchor','Plain'],MODELS=['Times9','Anchor',*ARMS]):
        sc.summarize()
    collect()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    run(p.parse_args().wait)
