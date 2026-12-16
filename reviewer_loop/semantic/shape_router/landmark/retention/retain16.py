"""Reserve low-variance output directions of the shared encoder for predictive signals."""
from probe16 import labels,read
from base16 import *
from switch15 import estimate_pair
from temporal15 import profiles
from fit15 import common
from scipy.linalg import eigh,null_space


def directions(x,w,orig,n):
    # Avoid changing the reference logits in real arithmetic prior to refitting LoRA.
    basis=null_space(np.column_stack([w,*orig]).T)
    z=x@basis
    z-=z.mean(0)
    _,v=eigh(z.T@z,subset_by_index=[0,n-1])
    return basis@v


def preserve(tr,u,target,subset=None):
    x=tr['x']
    n=target.shape[1]
    keep=np.ones(len(u),bool) if subset is None else subset
    mean=u[keep].mean(0)
    y=target[keep]-target[keep].mean(0)
    coef=ridge(u[keep]-mean,y,4096)
    z=(u-mean)@coef
    # Keep the added variation per signal at the RMS scale of a trunk coordinate.
    coef*=np.sqrt(x.var(0).mean())/np.maximum(1e-8,z.std(0))
    q=directions(x,tr['w'],tr['orig'],n)
    dw=coef@q.T
    return dw,-u.mean(0)@dw


def components(tr):
    y,t,fold=labels(tr)
    early=t[:,:3].mean(1)
    late=t[:,7:].mean(1)
    mid=t[:,3:7].mean(1)
    # Two independent contrasts span the three time bands after centering.
    return np.column_stack([y,early-late,mid-.5*(early+late)])


def initial(tr):
    st=tr['ck']['state']
    return {k.split('backbone.net.')[1]:v for k,v in st.items() if k.startswith('moe.backbone.net.')}


def update(st,dw,db):
    return {**st,'3.weight':st['3.weight']+torch.as_tensor(dw.T,dtype=torch.float32),
            '3.bias':st['3.bias']+torch.as_tensor(db,dtype=torch.float32)}


def proposals(tr,h):
    t=components(tr)
    st=initial(tr)
    # The subset affects training only. No route or auxiliary prediction at inference.
    for name,y,mask in [('Level',t[:,:1],None),('Time',t[:,1:],None),
                        ('Joint',t,None),('Focus',t,tr['r']==1)]:
        yield name,update(st,*preserve(tr,h,y,mask))


def transform(st,a,q):
    # Match B13 production BF16 and per-batch shapes.
    fn=torch.nn.functional
    p=a['patches'].cuda()
    params=[st[k].cuda() for k in ('0.weight','0.bias','3.weight','3.bias')]
    outputs=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x in p.split(128):
            hidden=fn.gelu(fn.linear(x.flatten(0,1),*params[:2]))
            outputs.append(fn.linear(hidden,*params[2:]).view(len(x),8,-1))
    h=torch.cat(outputs)
    return dict(**{k:v for k,v in q.items() if k not in ('x','h')},
                h=h.cpu(),x=(h.float()*q['w'].cuda()[:,:,None]).sum(1).cpu())


def data(i):
    tr=fit.training(i)
    inputs={k:read(i,k,tr['meta']) for k in TRAIN+KEYS}
    h=torch.cat([inputs[k][0]['hidden'] for k in TRAIN]).numpy().astype(float)
    a,q,d=inputs['train0']
    ref=transform(initial(tr),a,q)
    for j in ['h','x']:
        torch.testing.assert_close(ref[j],q[j],rtol=0,atol=0)
    return tr,inputs,h


def adapters(tr):
    pair=estimate_pair(tr)
    both=pair['Clock']+pair['Switch']-pair['Clock'][0]
    return both,np.stack([both[0]]*3)


def save(arm,tr,st,D,inputs,states):
    i=tr['seed']
    B,A=fit.factor(D,tr['w'])
    root=HERE/'models'/arm/f'run{i}'
    folder=HERE/'forced'/arm/f'run{i}'
    for f in (root,folder):f.mkdir(parents=True,exist_ok=True)
    path=root/'adapter.pt'
    ck=dict(B=torch.from_numpy(B),A=torch.from_numpy(A),arm=arm,seed=i,
            source=tr['meta']['source'],trunk=st)
    if not path.exists():torch.save(ck,path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    for k in ['seed','source','arm']:assert ck[k]==saved[k]
    for k in ['A','B','trunk']:torch.testing.assert_close(ck[k],saved[k],atol=1e-6,rtol=0)
    for k in KEYS:
        q=states[k]
        d=inputs[k][2]
        r=q['r'].numpy()
        z=fit.forced(q,saved['B'].numpy(),saved['A'].numpy(),tr)
        path=folder/f'{k}.npz'
        values=dict(id=d['id'],age=d['age'],forced=z,router=r)
        if not path.exists():np.savez(path,**values)
        with np.load(path) as f:
            for key,v in values.items():np.testing.assert_array_equal(v,f[key])


def load(arm,i,k,d):
    if arm in ('Parts','Balanced','Both','TimeShared','Roles','Phase'):
        return load_forced(arm,i,k,d)
    with np.load(HERE/f'forced/{arm}/run{i}/{k}.npz') as f:
        for j in ('id','age'):np.testing.assert_array_equal(d[j],f[j])
        r,z=f['router'],f['forced'].astype(float)
    with np.load(B14/f'forced/Parts/run{i}/{k}.npz') as f:
        np.testing.assert_array_equal(f['router'],r)
    return z,r


def report(i,arms):
    rows=[]
    for k in KEYS[1:]:
        d=block(k)
        for arm in arms:
            z,r=load(arm,i,k,d)
            l=losses(z,d['u'],d['event'])
            rows.append(dict(arm=arm,seed=i,schedule=k,**stats(z,r,d),
                             **{f'loss{j}':l[r==j,j].mean() for j in range(3)}))
    t=pd.DataFrame(rows)
    print(t.groupby('arm').mean(numeric_only=True)[['C','nll','loss1','loss2','E1','E2','swap']].round(7).to_string(),flush=True)
    return t


def trial(i,method=proposals):
    tr,inputs,h=data(i)
    arms=['Balanced','Both','TimeShared']
    for name,st in method(tr,h):
        states={k:transform(st,a,q) for k,(a,q,d) in inputs.items()}
        x=torch.cat([states[k]['x'] for k in TRAIN]).double().numpy()
        D,S=adapters(dict(tr,x=x))
        save(name,tr,st,D,inputs,states)
        arms.append(name)
    return report(i,arms)


if __name__=='__main__':
    import time
    tables=[]
    for i in FIRST:
        for _ in range(300):
            if (CACHE/f'run{i}/done.json').exists():break
            time.sleep(2)
        tables.append(trial(i))
        pd.concat(tables).to_csv(OUT/'pilot.csv',index=False)
