"""Unadjusted, exploratory B26.1. Keep separate from the locked B26 family."""
from score26 import *
from within26 import FOLLOW
from collections import defaultdict


def run(wait):
    data=s.cohorts()
    W=s.grid.paired_weights(data)
    refs=['Center','Shared','Times9','TimesAux']
    rows,verified,updates,dispatch=[],[],[],[]
    store=defaultdict(list)
    for i in SEEDS:
        p=FOLLOW/f'runs/Shared/run{i}'
        if wait:
            for _ in range(500):
                if (p/'verified.json').exists():break
                time.sleep(1)
        info=json.loads((p/'verified.json').read_text())
        ref=json.loads((path('Shared',i)/'verified.json').read_text())
        assert all(info[k]==ref[k] for k in ['orders','sha','weight','steps','initial','source'])
        verified.append(dict(info,arm='Within'))
        updates.append(pd.read_csv(p/'updates.csv').assign(arm='Within'))
        for k in KEYS[1:]:
            d=data[k]
            r=old('Anchor',i,k,d)[1]
            with np.load(p/(k+'.npz')) as f:
                for key in ['age','id']:np.testing.assert_array_equal(d[key],f[key])
                selected=f['router']
                for j in range(3):
                    for h in range(3):
                        dispatch.append(dict(seed=i,schedule=k,expert=j,reference=h,
                          from_anchor=((selected==j)&(r==h)).sum(),from_teacher=((selected==j)&(f['target']==h)).sum()))
                pred={'Within':sc.predictions(f['forced'].astype(float),selected,d)}
            with patch.multiple(prev,ARMS=['Center',*ARMS],path=path):
                pred.update({a:predict(a,i,k,d) for a in refs})
            m=r==1
            ix,masks=score22.masks(d['n'][m],d['age'][m],d['u'][m],d['event'][m])
            w=W[k][:,m].copy()
            def total(a):return ((w@a.T.astype('f'))*w[:,ix]).sum(1,dtype=float)
            for name,v in pred.items():
                vals,draws=s.values(d,r>=0,v,W[k])
                out={c:np.r_[pt,draw] for c,pt,draw in zip(s.COLS,vals,draws)}
                for col,mask in zip(score22.NAMES,masks):
                    if col not in ['within_m','within_l','mid_first','long_first']:continue
                    c=s.a.credit(v[0][m],ix,mask)
                    with np.errstate(invalid='ignore',divide='ignore'):
                        out[col]=np.r_[c.sum()/mask.sum(),total(c)/total(mask)]
                for col,q in out.items():store[name,col].append(q)
                rows.append(dict(seed=i,schedule=k,arm=name,**{col:q[0] for col,q in out.items()}))
        print('Follow-up verified',i,flush=True)
    records=[]
    freq=np.random.default_rng(8134).multinomial(6,np.full(6,1/6),size=1000)/6
    for col in out:
        for a in refs:
            v=np.subtract(store['Within',col],store[a,col]).reshape(6,3,-1).mean(1)
            valid=np.isfinite(v[:,1:]).all(0)
            stats,_=interval(v[:,0],v[:,1:][:,valid],freq[valid])
            records.append(dict(metric=col,control=a,draws=valid.sum(),**stats))
    for key,table in [('scores',rows),('verified',verified),('paired',records),('routes',dispatch)]:
        pd.DataFrame(table).to_csv(OUT/f'within_{key}.csv',index=False)
    pd.concat(updates).to_csv(OUT/'within_updates.csv',index=False)


if __name__=='__main__':run('--wait' in sys.argv)
