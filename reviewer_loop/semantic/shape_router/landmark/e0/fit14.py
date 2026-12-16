"""Train-only recalculation of B13 low-rank adapters. No change to the gate or head."""
from cache14 import HERE,BASE,CACHE,OUT,TRAIN,KEYS,SEEDS,b,source,digest,np,torch,json
from scipy.special import expit
import pandas as pd
from experts13 import losses
from data13 import block
FIRST=SEEDS[:3]
ARM0=['Parts','Mean','Center','Residual']


def read(i,k,meta):
    p=CACHE/f'run{i}/{k}.pt'
    assert meta['files'][k]==digest(p)
    q=torch.load(p,weights_only=True,map_location='cpu')
    d=block(k)
    for j,n in [('ids','id'),('age','age')]:
        np.testing.assert_array_equal(q[j].numpy(),d[n])
    return q,d


def targets(u,e):
    t=np.arange(12,121,12)
    hit=(np.searchsorted(t,u)[:,None]==np.arange(10))&e[:,None]
    known=(u[:,None]>=t)|hit
    return hit,known


def training(i):
    meta=json.loads((CACHE/f'run{i}/cache.json').read_text())
    assert meta['seed']==i and meta['source']==digest(source(i))
    ck=torch.load(source(i),map_location='cpu',weights_only=True)
    assert ck['sha']==meta['data'] and ck['arm']=='Parts' and ck['seed']==i
    st=ck['state']
    w=st['head_hazard.weight'].double().numpy().T
    bias=ck['offset'].double().numpy()+st['head_hazard.bias'].double().numpy()
    B,A=[st['moe.lora_'+n].numpy() for n in ('b','a')]
    orig=8*B.astype(float)@A.astype(float)@w
    xs,rs,us,es,ids=[],[],[],[],[]
    for k in TRAIN:
        q,d=read(i,k,meta)
        xs.append(q['x'].numpy())
        rs.append(q['r'].numpy())
        us.append(d['u'])
        es.append(d['event'])
        ids.append(d['id'])
    x,r,u,e,ids=map(np.concatenate,[xs,rs,us,es,ids])
    assert not np.intersect1d(ids,np.concatenate([block(k)['id'] for k in KEYS])).size
    return dict(x=x.astype(float),r=r,u=u,e=e,ids=ids,w=w,bias=bias,orig=orig,
                B=B,A=A,seed=i,ck=ck,meta=meta)


def project(x,s):
    # Remove the two directions responsible for a mean shift or linear risk tilt.
    a=x.mean(0)
    c=x.T@(s-s.mean())/len(x)
    q=np.linalg.qr(np.column_stack([a,c]))[0]
    return np.eye(x.shape[1])-q@q.T


def step(x,grad,info,df=3):
    fisher=x.T@(x*info[:,None])
    lam=np.trace(fisher)/df
    return np.linalg.solve(fisher+lam*np.eye(len(fisher)),x.T@grad)


def estimates(tr):
    x,w,r=tr['x'],tr['w'],tr['r']
    hit,known=targets(tr['u'],tr['e'])
    mean=tr['orig'].mean(0)
    z=x@(w+mean)+tr['bias']
    g=(hit-known*expit(z)).sum(1)
    info=(known*expit(z)*expit(-z)).sum(1)
    cen,res=[],[]
    for j in range(3):
        mask=r==j
        P=project(x[mask],z[mask].mean(1))
        cen.append(mean+P@(tr['orig'][j]-mean))
        delta=P@step(x[mask]@P,g[mask],info[mask])
        res.append(mean+delta[:,None])
    return dict(Mean=np.stack([mean]*3),Center=np.stack(cen),Residual=np.stack(res))


def factor(E,w):
    # Minimal-norm updates in the output subspace. Each map has rank at most 10.
    inv=np.linalg.pinv(w)
    b,a=[],[]
    for m in E:
        left,s,right=np.linalg.svd((m@inv)/8,full_matrices=False)
        root=np.sqrt(s[:16])
        b.append(left[:,:16]*root)
        a.append(right[:16]*root[:,None])
    B,A=np.stack(b).astype('f'),np.stack(a).astype('f')
    np.testing.assert_allclose(8*B.astype(float)@A.astype(float)@w,E,atol=1e-6,rtol=0)
    return B,A


@torch.no_grad()
def forced(q,B,A,tr):
    # Replicate the production forward_routed call using the cached backbone output.
    st=tr['ck']['state']
    W=st['head_hazard.weight'].cuda()
    bias=st['head_hazard.bias'].cuda()
    offset=tr['ck']['offset'].cuda()
    B,A=[torch.from_numpy(x).cuda() for x in (B,A)]
    h=q['h'].cuda()
    w=q['w'].cuda()
    out=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for t,p in zip(h.split(128),w.split(128)):
            vals=[]
            for j in range(3):
                ind=torch.full((t.shape[0]*8,),j,device='cuda',dtype=torch.long)
                dh=torch.bmm(torch.bmm(t.reshape(-1,1,256),B[ind]),A[ind]).reshape(t.shape)
                pool=((t+8*dh)*p[:,:,None]).sum(1)
                vals.append(torch.nn.functional.linear(pool,W,bias).float()+offset)
            out.append(torch.stack(vals,1))
    return torch.cat(out).cpu().numpy()


def save_adapter(tr,arm,B,A):
    dest=HERE/'models'/arm/f"run{tr['seed']}"
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'adapter.pt'
    obj=dict(arm=arm,seed=tr['seed'],source=tr['meta']['source'],
             B=torch.from_numpy(B),A=torch.from_numpy(A))
    if path.exists():
        old=torch.load(path,weights_only=True)
        for k in obj:
            if k in ['B','A']:
                torch.testing.assert_close(old[k],obj[k],atol=1e-6,rtol=0)
            else:
                assert old[k]==obj[k]
    else:
        torch.save(obj,path)


def evaluate(tr,arms,fun=estimates):
    i=tr['seed']
    mats=fun(tr)
    pars={'Parts':(tr['B'],tr['A'])}
    for arm in arms:
        if arm=='Parts':continue
        pars[arm]=factor(mats[arm],tr['w'])
        save_adapter(tr,arm,*pars[arm])
    checks=[]
    for k in TRAIN+KEYS:
        q,d=read(i,k,tr['meta'])
        r=q['r'].numpy()
        for arm,(B,A) in pars.items():
            z=forced(q,B,A,tr)
            actual=z[np.arange(len(r)),r]
            if arm=='Parts':
                np.testing.assert_array_equal(actual,q['z'].numpy())
                if k in KEYS:
                    with np.load(BASE/'forced/Parts'/f'run{i}/{k}.npz') as orig:
                        np.testing.assert_array_equal(z,orig['forced'])
            dest=HERE/'forced'/arm/f'run{i}'
            dest.mkdir(parents=True,exist_ok=True)
            path=dest/f'{k}.npz'
            values=dict(id=d['id'],age=d['age'],router=r,forced=z)
            if path.exists():
                with np.load(path) as f:
                    for key,v in values.items():np.testing.assert_array_equal(v,f[key])
            else:
                np.savez(path,**values)
            if k in KEYS:
                S=np.exp(-np.logaddexp(0.,actual.astype(float)).cumsum(1))
                loss=losses(z,d['u'],d['event'])
                l=loss[np.arange(len(r)),r]
                e0=(l-loss.mean(1))[r==0].mean()*1.5
                gain=(loss.mean(0)@np.bincount(r)/len(r))-l.mean()
                c=b.a.simple(-b.a.restricted_mean(S),d['u'],d['event'])
                checks.append(dict(arm=arm,schedule=k,seed=i,C=c,nll=l.mean(),E0=e0,gain=gain))
    result=pd.DataFrame(checks)
    print(i,result[result.schedule!='plan'].groupby('arm').mean(numeric_only=True).round(7).to_string(),flush=True)
    return result


def run(seeds,arms=ARM0,fun=estimates):
    for i in seeds:
        tr=training(i)
        evaluate(tr,arms,fun)


if __name__=='__main__':
    import sys
    run([int(i) for i in sys.argv[1:]] or FIRST)
