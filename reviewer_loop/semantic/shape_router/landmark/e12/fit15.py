"""B15 train-only auxiliary fits with frozen upstream features, routes and hazard head."""
from common15 import *
from transfer14 import shift_level
from score14 import raw
from exchange14 import PAIRS
from scipy.linalg import solve


def aux(tr):
    with np.load(HERE/'views.npz') as f:
        np.testing.assert_array_equal(f['id'],tr['ids'])
        V=f['z'].mean(2)
        fold=f['fold']
    with np.load(B14/'auxiliary.npz') as f:
        np.testing.assert_array_equal(f['id'],tr['ids'])
        np.testing.assert_array_equal(f['fold'],fold)
        old=f['z'].mean(1)
    return np.column_stack([V,old]),fold


def ridge(x,y,pen):
    H=x.T@x
    return solve(H+np.trace(H)/pen*np.eye(len(H)),x.T@y,assume_a='pos')


def common(tr,y,portion=.5,pen=512):
    x,r,w=tr['x'],tr['r'],tr['w']
    m=tr['orig'].mean(0)
    z=x@(w+m)+tr['bias']
    raw=y-z.mean(1)
    full=ridge(x,raw,pen)
    const=ridge(x,np.ones(len(x)),1024)
    hit,known=targets(tr['u'],tr['e'])
    shift=shift_level(z+portion*(x@full)[:,None],hit,known)
    base=m+(portion*full+const*shift)[:,None]
    initial=x@(w+m).mean(1)
    v=(w+base).mean(1)
    h=x@v
    ratio=initial.std()/h.std()
    shared=base+((ratio-1)*v+const*(initial.mean()-ratio*h.mean()))[:,None]
    return shared,raw-x@full,ratio*portion


def view_fits(tr):
    x,r=tr['x'],tr['r']
    V,fold=aux(tr)
    y=V.mean(1)
    shared,resid,scale=common(tr,y)
    z=x@(tr['w']+shared)+tr['bias']
    P=fit.project(x,z.mean(1))
    views=V[:,:3]-y[:,None]
    rows=[]
    for j in range(3):
        take=r==j
        local=ridge(x[take],np.column_stack([resid,views])[take],128)
        rows.append(scale*P@local)
    coeff=np.stack(rows)
    result={'Common':np.stack([shared]*3)}
    for arm,order in [('Linked',[0,1,2]),('Reverse',[0,2,1]),('Uniform',[-1,-1,-1])]:
        update=np.stack([row[:,0]+(row[:,j+1] if j>=0 else 0) for j,row in zip(order,coeff)])
        result[arm]=shared+update[:,:,None]
    return result


def load_forced(arm,i,k,d):
    if arm in ['Balanced','Parts','Tied','Joint']:
        return raw(arm,i,k,d)
    with np.load(HERE/f'forced/{arm}/run{i}/{k}.npz') as f:
        for j in ('id','age'):np.testing.assert_array_equal(f[j],d[j])
        r,z=f['router'],f['forced'].astype(float)
    with np.load(B14/f'forced/Balanced/run{i}/{k}.npz') as old:
        np.testing.assert_array_equal(old['router'],r)
    return z,r


def stats(z,r,d):
    l=losses(z,d['u'],d['event'])
    m=np.stack([l[r==j].mean(0) for j in range(3)])
    a=z[np.arange(len(z)),r].astype(float)
    S=np.exp(-np.logaddexp(0.,a).cumsum(1))
    mu=b.a.restricted_mean(S)
    C=b.a.simple(-mu,d['u'],d['event'])
    gap=1.5*(np.diag(m)-m.mean(1))
    loss=l[np.arange(len(r)),r].mean()
    return dict(C=C,nll=loss,E1=gap[1],E2=gap[2],swap=.5*(m[1,2]+m[2,1]-m[1,1]-m[2,2]),
                match=l.mean(0)@np.bincount(r)/len(r)-loss)


def run(seeds,method=view_fits,train=False):
    for i in seeds:
        tr=fit.training(i)
        mats=method(tr)
        params={}
        for arm,m in mats.items():
            B,A=fit.factor(m,tr['w'])
            dest=HERE/f'models/{arm}/run{i}'
            dest.mkdir(parents=True,exist_ok=True)
            path=dest/'adapter.pt'
            config=dict(arm=arm,seed=i,source=tr['meta']['source'])
            if not path.exists():
                torch.save(dict(**config,B=torch.from_numpy(B),A=torch.from_numpy(A)),path)
            saved=torch.load(path,weights_only=True,map_location='cpu')
            assert all(saved[j]==v for j,v in config.items())
            for j,v in [('B',B),('A',A)]:
                np.testing.assert_allclose(saved[j].numpy(),v,atol=1e-6,rtol=0)
            params[arm]=(saved['B'].numpy(),saved['A'].numpy())
        rows=[]
        for k in (TRAIN+KEYS if train else KEYS):
            q,d=fit.read(i,k,tr['meta'])
            r=q['r'].numpy()
            for arm,(B,A) in params.items():
                z=fit.forced(q,B,A,tr)
                dest=HERE/f'forced/{arm}/run{i}'
                dest.mkdir(parents=True,exist_ok=True)
                path=dest/f'{k}.npz'
                if not path.exists():np.savez(path,id=d['id'],age=d['age'],router=r,forced=z)
                stored,route=load_forced(arm,i,k,d)
                np.testing.assert_array_equal(stored,z)
                np.testing.assert_array_equal(route,r)
                if k in KEYS[1:]:rows.append(dict(arm=arm,**stats(z,r,d)))
        print(i,pd.DataFrame(rows).groupby('arm').mean().round(7).to_string(),flush=True)


if __name__=='__main__':run(FIRST)
