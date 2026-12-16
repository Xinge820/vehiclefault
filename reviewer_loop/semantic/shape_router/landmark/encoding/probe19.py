"""Same training IDs and same masked hazard objective at every representation."""
from base19 import *


def extract(i):
    d,z=training(i)
    path=CACHE/f'run{i}.npz'
    if not path.exists():
        root=f.B16/f'cache/run{i}'
        meta=json.loads((root/'done.json').read_text())
        assert meta['source']==digest(source(i))
        ids,route=[],[]
        layers={j:[] for j in ('dual','fused','hidden')}
        for k in TRAIN:
            a=cache17.read(root,k,meta)
            with np.load(STORE/f'run{i}/{k}.npz') as q:
                np.testing.assert_array_equal(a['ids'].numpy(),q['id'])
                np.testing.assert_array_equal(a['age'].numpy(),q['age'])
                ids.append(q['id'])
                route.append(q['r']==1)
            for j in layers:layers[j].append(a[j].float().numpy()[route[-1]])
        ids=np.concatenate(ids)
        _,fold=aux(dict(ids=ids))
        mask=np.concatenate(route)
        np.testing.assert_array_equal(ids[mask],d['id'])
        np.savez(path,id=d['id'],fold=fold[mask],**{j:np.concatenate(v) for j,v in layers.items()})
    with np.load(path) as c:
        np.testing.assert_array_equal(c['id'],d['id'])
        return d,z,{j:c[j] for j in c}


def terms(u,e,z):
    hit,known=fit.targets(u,e)
    p=expit(z)
    return (hit-known*p).sum(1),(known*p*(1-p)).sum(1)


def nll(u,e,z):
    hit,known=fit.targets(u,e)
    return (known*np.logaddexp(0,z)-hit*z).sum(1)


def probe(i):
    d,z,layers=extract(i)
    fold=layers.pop('fold')
    layers.pop('id')
    layers['shared']=d['x']
    u,e,n=[d[k] for k in ['u','event','n']]
    g,h=terms(u,e,z)
    rows=[]
    for name,x in layers.items():
        x=x.astype(float)
        for lo,hi in [(13,18),(13,24),(25,32)]:
            m=(n>=lo)&(n<=hi)
            y=np.zeros(len(z))
            for k in np.unique(fold):
                a=m&(fold!=k)
                b=m&(fold==k)
                assert not np.intersect1d(d['id'][a],d['id'][b]).size
                mu=np.average(x[a],0,weights=h[a])
                X=x[a]-mu
                H=X.T@(X*h[a,None])
                v=.5*solve(H+np.eye(len(H))*np.trace(H)/16,X.T@g[a],assume_a='pos')
                y[b]=(x[b]-mu)@v
            val=nll(u,e,z+y[:,None])-nll(u,e,z)
            rows.append(dict(seed=i,layer=name,lo=lo,hi=hi,n=m.sum(),ids=len(np.unique(d['id'][m])),
                             events=(e[m]&(u[m]<=120)).sum(),width=x.shape[1],delta=val[m].mean(),
                             alignment=np.mean(g[m]*y[m]),sd=y[m].std()))
    print('Probed',i,flush=True)
    return rows


if __name__=='__main__':
    rows=[]
    for i in SEEDS:
        rows.extend(probe(i))
        df=pd.DataFrame(rows)
        df.to_csv(OUT/'probes.csv',index=False)
    print(df.groupby(['lo','hi','layer']).delta.mean())
