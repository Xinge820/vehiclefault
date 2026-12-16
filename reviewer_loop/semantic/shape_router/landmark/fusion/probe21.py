"""Intervene at the concatenation only. Preserve the numerical skip and dispatch."""
from base21 import *


def boost(x,mean,gain):
    a,c=x.split([256,x.shape[-1]-256],dim=-1)
    return torch.cat((a,mean+gain*(c-mean)),dim=-1)


def shuffle(r,n,seed):
    rng=np.random.default_rng(seed)
    group=r*3+np.digitize(n,[13,25])
    ids=np.arange(len(n))
    for j in np.unique(group):
        p=rng.permutation(np.flatnonzero(group==j))
        ids[p]=np.roll(p,1)
    np.testing.assert_array_equal(group[ids],group)
    return ids


@torch.no_grad()
def capture(model,d,entry,limit=None):
    net=model.net.eval()
    ctx,_=batches.aligned(d,entry)
    x,m=d['patch']
    rows=[]
    for p,v,c in zip(x[:limit].split(128),m[:limit].split(128),ctx[:limit].split(128)):
        buf=[]
        hook=net.fusion_proj.register_forward_pre_hook(lambda mod,args:buf.append(args[0]))
        try:out,z=adapter.forward(net,p,v,model.offset,c)
        finally:hook.remove()
        a=buf[0][:,:,:256]
        sem=buf[0][:,0,256:]
        assert torch.equal(sem[:,None,:].expand(-1,8,-1),buf[0][:,:,256:])
        rows.append(dict(a=a,c=sem,w=out['pool_weights'],r=out['top1'].flatten(),z=z,m=v.bool()))
    return {k:torch.cat([row[k] for row in rows]) for k in rows[0]}


def rms(a):
    return a.float().square().mean().sqrt().item()


def describe(net,q,mask,ref_t=None,ref_c=None):
    W=net.fusion_proj[0].weight.float()
    a,c,w=[q[k][mask].float() for k in ('a','c','w')]
    x=(a*w[:,:,None]).sum(1)
    mu=x.mean(0) if ref_t is None else ref_t
    center=c.mean(0) if ref_c is None else ref_c
    temporal=x@W[:,:256].T
    semantic=c@W[:,256:].T
    t=rms((x-mu)@W[:,:256].T)
    s=rms((c-center)@W[:,256:].T)
    tc=rms(temporal-temporal.mean(0))
    sc0=rms(semantic-semantic.mean(0))
    return dict(n=len(c),temporal=rms(temporal),semantic=rms(semantic),t_delta=t,s_delta=s,
            t_group=tc,s_group=sc0,ratio=sc0/max(tc,1e-12),mean_cos=c.mean(0).square().sum().item(),
            unit=c.norm(dim=1).mean().item()),mu,center


@torch.no_grad()
def reference(model,rows,ctx,i):
    q=capture(model,rows['train0'],ctx['train0'],2048)
    info,mu,center=describe(model.net,q,slice(None))
    gain=float(np.clip(.1/max(info['ratio'],1e-12),1.,8.))
    print('Train scale',i,info['ratio'],gain,flush=True)
    return mu,center,gain,dict(seed=i,schedule='train0',group='all',gain=gain,**info)


@torch.no_grad()
def changed(model,q,mean,perm,gain):
    net=model.net
    outputs={k:[] for k in ['Original','Mean','Shuffle','NoTime','Boost','NoSem']}
    for j in range(0,len(q['c']),128):
        s=slice(j,j+128)
        a,c,r,w,m=[q[k][s] for k in ('a','c','r','w','m')]
        probs=torch.nn.functional.one_hot(r,3).float()[:,None,:].expand(-1,8,-1).reshape(-1,3)
        for name in outputs:
            sem={'Mean':mean.expand_as(c),'Shuffle':q['c'][perm[s]],'NoSem':torch.zeros_like(c)}.get(name,c)
            x=torch.cat([torch.zeros_like(a) if name=='NoTime' else a,sem[:,None,:].expand(-1,8,-1)],-1)
            if name=='Boost':x=boost(x,mean,gain)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=(a+net.fusion_proj(x)).masked_fill(~m[:,:,None],0.)
                h=net.moe.forward_routed(y.flatten(0,1),probs).reshape(len(y),8,-1)
                z=net.head_hazard((h*w[:,:,None]).sum(1)).float()+model.offset
            outputs[name].append(z)
    out={k:torch.cat(v) for k,v in outputs.items()}
    torch.testing.assert_close(out['Original'],q['z'],atol=1e-6,rtol=0)
    return {k:v.cpu().numpy() for k,v in out.items()}


@torch.no_grad()
def diagnose(model,rows,ctx,i,mu,center,gain):
    folder=ROOT/f'fixed/run{i}'
    folder.mkdir(parents=True,exist_ok=True)
    result=[]
    for j,k in enumerate(KEYS[1:]):
        d=rows[k]
        q=capture(model,d,ctx[k])
        r=q['r'].cpu().numpy()
        n=d['dense'][1].sum(1).cpu().numpy()
        z,orig=old('Anchor',i,k,d)
        np.testing.assert_array_equal(orig,r)
        np.testing.assert_array_equal(z[np.arange(len(r)),r],q['z'].cpu().numpy())
        perm=shuffle(r,n,3100+i*4+j)
        pred=changed(model,q,center,torch.as_tensor(perm,device='cuda'),gain)
        np.savez(folder/(k+'.npz'),id=d['id'],age=d['age'],router=r,**pred)
        for name,mask in [('all',r>=0),('medium',(r==1)&(n>=13)&(n<=24)),('long',(r==1)&(n>=25))]:
            info,_,_=describe(model.net,q,torch.as_tensor(mask,device='cuda'),mu,center)
            result.append(dict(seed=i,schedule=k,group=name,gain=gain,unchanged=(perm[mask]==np.flatnonzero(mask)).sum(),**info))
    return result
