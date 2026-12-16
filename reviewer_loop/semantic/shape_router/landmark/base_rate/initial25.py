"""Measure changes before any optimizer step caused by finite-precision rebasing."""
from base25 import *
from common24 import components
import time


def main(wait):
    data=sc.s.cohorts()
    rows=[]
    for i in SEEDS:
        root=ROOT/f'runs/Center/run{i}'
        if wait:
            for _ in range(600):
                if (root/'initial.csv').exists():break
                time.sleep(1)
        for k in KEYS[1:]:
            d=data[k]
            original,r=old('Anchor',i,k,d)
            with np.load(root/f'initial_{k}.npz') as q:
                for j in ('age','id'):np.testing.assert_array_equal(q[j],d[j])
                np.testing.assert_array_equal(q['router'],r)
                initial,base=q['forced'].astype(float),q['base'].astype(float)
            risk=[sc.predictions(z,r,d)[0] for z in [original,initial]]
            for group,m in [('all',r>=0),('medium',(r==1)&(sc.band(d['n'])==1)),('long',(r==1)&(d['n']>=25))]:
                ix,pairs=sc.s.a.matrices(d['u'][m],d['event'][m])
                x,y=[sc.s.a.credit(v[m],ix,pairs) for v in risk]
                rows.append(dict(seed=i,schedule=k,group=group,anchor=x.sum()/pairs.sum(),
                                 initial=y.sum()/pairs.sum(),changed=(x!=y).sum()/pairs.sum(),
                                 mean_time=abs(risk[0][m]-risk[1][m]).mean(),
                                 **components(initial[m],base[m])))
        pd.DataFrame(rows).to_csv(OUT/'center/rounding.csv',index=False)
        print('Initial metrics',i,flush=True)


if __name__=='__main__':
    (OUT/'center').mkdir(exist_ok=True)
    main('--wait' in sys.argv)
