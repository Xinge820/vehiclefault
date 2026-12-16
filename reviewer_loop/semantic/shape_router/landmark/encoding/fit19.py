"""Expose one risk direction through the existing shared layer and E1 matrices."""
from probe19 import *
from scipy.linalg import null_space,orth
from fit18 import project
MAIN='Hidden'
ARMS=[MAIN,'Lost','Kept','Silent']


def step(x,d,z):
    n=d['n']
    P=project(x,n)
    X=x@P
    m=(n>=13)&(n<=18)
    L=X[n>=25]
    V=X[m]
    g,h=terms(d['u'][m],d['event'][m],z[m])
    H=V.T@(V*h[:,None])
    reg=np.trace(H)/16*np.eye(len(H))+h.sum()*(L.T@L)/len(L)
    return .5*P@solve(H+reg,V.T@g,assume_a='pos')


def channel(W,B):
    # Mask the shared readout and every native LoRA input in exact arithmetic.
    Q=null_space(np.column_stack([W,*B]).T)
    # Least concentrated column keeps the BF16 perturbation spread over coordinates.
    return Q[:,np.argmin(np.abs(Q).max(0))]


def install(st,q,v,scale):
    M=st['3.weight'].double().numpy()
    b=st['3.bias'].double().numpy()
    return rt.update(st,np.outer(v/scale-q@M,q),-(q@b)*q)


def proposals(d,z,h,M):
    for name,Q in [('Hidden',None),('Lost',null_space(M)),('Kept',orth(M.T))]:
        v=step(h,d,z) if Q is None else Q@step(h@Q,d,z)
        yield name,v


def write(ck,base,W,D,q,v,h,arm,st=None):
    scale=np.std(h@v)/base
    if scale<=1e-9:raise ValueError('Degenerate correction')
    if st is None:st=install(ck['trunk'],q,v,scale)
    A,B=[ck[k].numpy().copy() for k in ('A','B')]
    if arm!='Silent':
        b,a=fit.factor((D[1]+scale*q[:,None])[None],W)
        B[1],A[1]=b[0],a[0]
    obj=dict(ck,trunk=st,A=torch.from_numpy(A),B=torch.from_numpy(B),arm=arm)
    return obj


def archive(arm,i,obj):
    path=ROOT/f'models/{arm}/run{i}/adapter.pt'
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():torch.save(obj,path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    for k in ['arm','seed','source']:assert saved[k]==obj[k]
    for k in ['A','B','trunk']:torch.testing.assert_close(saved[k],obj[k],rtol=0,atol=1e-6)
    return saved


def forward(i,models,b):
    root=f.B16/f'cache/run{i}'
    meta=json.loads((root/'done.json').read_text())
    assert digest(source(i))==meta['source']
    rows=[]
    for k in KEYS:
        a=cache17.read(root,k,meta)
        q=torch.load(STORE/f'run{i}/{k}.pt',weights_only=True,map_location='cpu')
        data=block(k)
        original,r=old('Anchor',i,k,data)
        for key,field in [('ids','id'),('age','age')]:
            np.testing.assert_array_equal(a[key].numpy(),data[field])
            np.testing.assert_array_equal(q[key].numpy(),data[field])
        np.testing.assert_array_equal(q['r'].numpy(),r)
        for arm,obj in models.items():
            t=rt.transform(obj['trunk'],a,q)
            logits=fit.forced(t,obj['B'].numpy(),obj['A'].numpy(),dict(ck=b))
            path=ROOT/f'forced/{arm}/run{i}/{k}.npz'
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.exists():np.savez(path,id=data['id'],age=data['age'],forced=logits,router=r)
            np.testing.assert_array_equal(load(arm,i,k,data)[0],logits)
            for j in range(3):
                err=np.abs(logits[:,j]-original[:,j])
                rows.append(dict(arm=arm,seed=i,schedule=k,expert=j,mae=err.mean(),maximum=err.max()))
    return rows


def load(arm,i,k,d):
    if arm not in ARMS:return old(arm,i,k,d)
    with np.load(ROOT/f'forced/{arm}/run{i}/{k}.npz') as v:
        for name in ['id','age']:np.testing.assert_array_equal(v[name],d[name])
        z,r=v['forced'].astype(float),v['router']
    np.testing.assert_array_equal(r,old('Anchor',i,k,d)[1])
    return z,r


def train(i):
    d,z,layers=extract(i)
    ck,b,W,bias,D=ref(i)
    h=layers['hidden'].astype(float)
    M=ck['trunk']['3.weight'].double().numpy()
    q=channel(W,ck['B'].double().numpy())
    np.testing.assert_allclose(q@np.column_stack([W,*D]),0,atol=1e-10)
    base=np.sqrt(d['x'].astype(float).var(0).mean())
    models,rows={},[]
    for arm,v in proposals(d,z,h,M):
        y=h@v
        obj=write(ck,base,W,D,q,v,h,arm)
        models[arm]=archive(arm,i,obj)
        if arm==MAIN:models['Silent']=archive('Silent',i,dict(ck,arm='Silent',trunk=obj['trunk']))
        for j in range(4):
            m=np.digitize(d['n'],[13,19,25])==j
            np.testing.assert_allclose(y[m].mean(),0,atol=1e-9)
            rows.append(dict(seed=i,arm=arm,group=j,n=m.sum(),sd=y[m].std(),mean=y[m].mean(),
                             null_share=np.linalg.norm(null_space(M).T@v)**2/(v@v)))
    result=forward(i,models,b)
    print('Fitted',i,flush=True)
    return rows,result


def run():
    rows,errors=[],[]
    for i in SEEDS:
        t,e=train(i)
        rows+=t
        errors+=e
        pd.DataFrame(rows).to_csv(OUT/'train.csv',index=False)
        pd.DataFrame(errors).to_csv(OUT/'changes.csv',index=False)


if __name__=='__main__':run()
