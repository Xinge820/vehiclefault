"""Second pilot. Train the shared MLP with a target for missed risk, not the route."""
from retain16 import *
from transfer14 import shift_level


def missing(tr):
    level,timing,fold=labels(tr)
    x=tr['x']
    z=x@(tr['w']+tr['orig'].mean(0))+tr['bias']
    d=level-z.mean(1)
    # Subtract the component already recoverable by the original shared features.
    return d-x@ridge(x,d,4096)


def refit(tr,inputs,h):
    u=torch.cat([inputs[k][0]['patches'] for k in TRAIN]).cuda()
    alpha=torch.cat([inputs[k][1]['w'] for k in TRAIN]).cuda()[:,:,None]
    def gpu(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
    st=initial(tr)
    W=tr['w']+tr['orig'].mean(0)
    old=tr['x']@W
    level,timing,_=labels(tr)
    mean=old.mean(1)
    y=level+(mean.mean()-level.mean())
    # Blend the reference level with the vehicle-folded level at equal weight.
    y=.5*(mean+y)
    y=mean.mean()+(y-y.mean())*(mean.std()/y.std())
    goal=gpu(y)
    anchors=gpu(old-old.mean(1,keepdims=True))
    truth=gpu(timing-(tr['bias']-tr['bias'].mean()))
    r=gpu(tr['r'])
    W=gpu(W)
    fn=torch.nn.functional
    for name in ['Distill','Protect','Timed']:
        vals=[torch.nn.Parameter(st[k].cuda().clone()) for k in ('0.weight','0.bias','3.weight','3.bias')]
        opt=torch.optim.AdamW(vals,lr=0.00008,weight_decay=.01)
        generator=torch.Generator(device='cuda').manual_seed(811+tr['seed'])
        for epoch in range(3):
            for ix in torch.randperm(len(u),device='cuda',generator=generator).split(512):
                v=fn.gelu(fn.linear(u[ix],*vals[:2]))
                z=(fn.linear(v,*vals[2:])*alpha[ix]).sum(1)@W
                level=z.mean(1)
                profile=z-level[:,None]
                shape=anchors[ix]
                if name=='Timed':shape=.5*(shape+truth[ix])
                weight=1.+(r[ix]==1).float()*(name!='Distill')
                loss=(weight*((level-goal[ix]).square()+(profile-shape).square().mean(1))).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vals,1.,error_if_nonfinite=True)
                opt.step()
        yield name,dict(zip(('0.weight','0.bias','3.weight','3.bias'),[v.detach().cpu() for v in vals]))
    yield 'Residual',update(st,*preserve(tr,h,missing(tr)[:,None]))


def pilot(i):
    tr,inputs,h=data(i)
    arms=['Balanced','Both','Level']
    D,S=adapters(tr)
    for name,st in refit(tr,inputs,h):
        states={k:transform(st,a,q) for k,(a,q,d) in inputs.items()}
        x=torch.cat([states[k]['x'] for k in TRAIN]).double().numpy()
        d,_=adapters(dict(tr,x=x))
        save(name,tr,st,d,inputs,states)
        arms.append(name)
        if name!='Residual':
            save(name+'Fixed',tr,st,D,inputs,states)
            arms.append(name+'Fixed')
    return report(i,arms)


if __name__=='__main__':
    t=[]
    for i in FIRST:
        t.append(pilot(i))
        pd.concat(t).to_csv(OUT/'learn.csv',index=False)
