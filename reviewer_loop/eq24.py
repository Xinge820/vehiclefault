"""Paired full-model regularizer experiment, deliberately separate from original artifacts."""
from pathlib import Path
import os, time, hashlib, argparse, sys, random, json
import torch
import torch.nn.functional as F
import numpy as np
HERE=Path(__file__).resolve().parent
REV=HERE.parent/'scania_revision'
sys.path.insert(0,str(REV))
import train as base
sys.path.insert(0,str(REV))
import replay
assert Path(replay.__file__).parent==REV
from neural import targets
from src.utils.lossfunction import calculate_expected_time
SEEDS=(42,1,2)
H=base.HORIZON
assert H==120 and base.K==10

def terms(z,completed,hit,u):
    known=completed*(1-hit)
    nll=(F.softplus(z)*known+F.softplus(-z)*hit).sum(1).mean()
    s=F.logsigmoid(-z).cumsum(1).exp()
    # Equation 22, identical to trapezoidal area on this endpoint grid.
    mu=(.5+s[:,:-1].sum(1)+.5*s[:,-1])*base.DELTA
    residual=mu-u.clamp(max=H)
    d=hit.sum(1)
    def rms(err,mask):
        n=mask.sum()
        return ((err.square()*mask).sum()/(n+1e-6)+1e-6).sqrt()*(n>0)
    return nll,rms(residual,d),rms(F.relu(-residual),1-d),mu

def checks():
    t=np.array([.1,12.,13.,59.,119.8,120.,120.,128.,200.])
    e=np.array([0,1,0,1,0,1,0,1,0],bool)
    a,b=targets(t,e)
    a,b,u=[torch.tensor(x,dtype=torch.float64) for x in (a==1,b,t)]
    z=torch.linspace(-5,1,90,dtype=u.dtype).reshape(9,10).requires_grad_()
    nll,reg,pen,mu=terms(z,a,b,u)
    centers=torch.arange(6.,120.,12.,dtype=z.dtype)
    torch.testing.assert_close(mu,calculate_expected_time(z,centers,T_max=H))
    torch.testing.assert_close(nll,base.objective(z,a,b,u)[0])
    D=b.sum(1).bool()
    diff=mu-u.clamp(max=H)
    torch.testing.assert_close(reg,((diff[D]**2).sum()/(D.sum().double()+1e-6)+1e-6).sqrt())
    torch.testing.assert_close(pen,((diff[~D].clamp(max=0)**2).sum()/((~D).sum().double()+1e-6)+1e-6).sqrt())
    gp=torch.autograd.grad(pen,z)[0]
    active=(~D)&(diff<0)
    assert active.any() and (~active).any() and (gp[~active]==0).all() and (gp[active]>0).all()
    assert terms(z[D],a[D],b[D],u[D])[2]==0 and terms(z[~D],a[~D],b[~D],u[~D])[1]==0
    # Exhaust the inequality on a small grid, including administrative censoring at H.
    for T in range(1,153):
        for C in range(min(T,121)):
            p=np.arange(-10,151)
            assert (np.maximum(C-p,0)**2 <= (min(T,H)-p)**2).all()
    print('Eq.22/23/24, likelihood, gradients, empty masks, boundaries and squared lower-bound checks passed')

def digest(params):
    h=hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def fit(folder,seed,weight,*,scaled=False,name="V2"):
    assert name in ("V2","TimesNet","LSTM") and (scaled or name=="V2")
    folder.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    data=np.load(base.PILOT/'development.npz')
    tr=base.cohort(data,'train',name)
    va=base.cohort(data,'val',name)
    u,e=data['val_u'],data['val_event']
    net=base.model_for(name,data['train_x'].shape[-1],tr[0]).cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    npar=sum(p.numel() for p in params)
    assert (name!='V2' or npar==6286225) and len(tr[0])==16072 and len(u)==3455
    meta=dict(model=name,seed=seed,weight=weight,npar=npar,initial=digest(params),orders=[],time_scale='horizon' if scaled else 'raw')
    if scaled:
        from horizon_loss import horizon_loss
        edges=torch.arange(1,base.K+1,device='cuda',dtype=torch.float32)*base.DELTA
        repaired=torch.tensor(data['train_event'],device='cuda',dtype=torch.bool)
    print(name,seed,weight,meta['initial'])
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01 if name=='V2' else .001)
    offset=((tr[3].sum(0)+.5)/((tr[2]*(1-tr[3])).sum(0)+.5)).log()
    gen=torch.Generator(device='cuda').manual_seed(seed)
    best=-1.
    records=[]
    for ep in range(1,13):
        start=time.monotonic()
        net.train()
        if name=='V2': net.sem_encoder.backbone.eval()
        ids=torch.randperm(len(tr[0]),device='cuda',generator=gen)
        meta['orders'].append(digest([ids]))
        parts=[]
        for idx in ids.split(base.BATCH):
            x,m,a,b,t=[h[idx] for h in tr]
            opt.zero_grad(set_to_none=True)
            out,z=base.forward(net,name,x,m,offset)
            route=out.get('loss_route',z.new_zeros(()))
            if scaled:
                pieces=horizon_loss(z,t,repaired[idx],edges)
                n,r,c,_=pieces
                loss=pieces.objective(route=route,censor_weight=weight)
            else:
                n,r,c,_=terms(z,a,b,t)
                loss=n+.8*r+weight*c+route
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            parts.append(torch.stack([n,r,c,route]).detach()*len(idx))
        net.eval()
        zs=[]; routes=[]; teachers=[]
        with torch.no_grad(),base.validation_periods(net,tr,name) as periods:
            for x,m in zip(va[0].split(base.BATCH),va[1].split(base.BATCH)):
                out,z=base.forward(net,name,x,m,offset)
                zs.append(z)
                if name=='V2':
                    routes.append(out['top1'])
                    teachers.append(out['teacher_target'])
            z=torch.cat(zs)
            S=F.logsigmoid(-z.double()).cumsum(1).exp().cpu().numpy()
            assert np.isfinite(S).all()
            C=base.score(u,e,1-S[:,-1])
        record=dict(epoch=ep,train_components=(torch.stack(parts).sum(0)/len(tr[0])).cpu().tolist(),C120=float(C),sec=round(time.monotonic()-start,2))
        print(record)
        records.append(record)
        if C>best:
            best,best_ep=C,ep
            state={k:v.cpu() for k,v in net.state_dict().items() if not k.startswith('sem_encoder.backbone.')}
            torch.save(dict(epoch=ep,offset=offset.cpu(),state=state,periods=periods,seed=seed,lambda_cens=weight,
                time_scale=meta['time_scale'],horizon=H),folder/(name+'.pt'))
            details=dict(router=torch.cat(routes).cpu().numpy(),teacher=torch.cat(teachers).cpu().numpy()) if routes else {}
            np.savez(folder/(name+'.npz'),id=data['val_id'],S=S,epoch=ep,**details)
        if ep>=6 and ep-best_ep>=3: break
    meta.update(history=records,epoch=best_ep)
    return meta

def run(root):
    checks()
    for seed in SEEDS:
        for tag,weight in [('off',0.),('on',.15)]:
            folder=root/f'run{seed}'/tag
            if (folder/'verified.json').is_file():
                print('already verified',folder)
                continue
            meta=fit(folder,seed,weight)
            torch.cuda.empty_cache()
            replay.replay('V2',folder)
            torch.cuda.empty_cache()
            if tag=='on':
                other=folder.parent/'off'
                ref=json.loads((other/'verified.json').read_text())
                assert meta['initial']==ref['initial']
                n=min(len(ref['orders']),len(meta['orders']))
                assert ref['orders'][:n]==meta['orders'][:n]
                for key in ['id','teacher']:
                    np.testing.assert_array_equal(np.load(folder/'V2.npz')[key],np.load(other/'V2.npz')[key])
                print('Matched order, initialization, vehicles and teacher',seed)
            (folder/'verified.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.out is None: checks()
    else: run(args.out)
