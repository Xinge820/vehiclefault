"""Strict age-100 Scania development comparison, discrete survival plus event RMSE."""
from pathlib import Path
import random, sys, time, argparse
import torch
import torch.nn.functional as F
import numpy as np
HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/'scania_landmark_pilot'
sys.path.insert(0,str(PILOT))
from neural import K,DELTA,BATCH,build,tensors,validation_periods,score,HORIZON
from src.utils.lossfunction import legacy_event_conditional_time

def objective(logits,completed,hit,actual):
    # P(event in bin j) = h_j prod_{k<j}(1-h_k). A censored partial bin supplies no
    # end-of-bin survival observation. A completed event bin must not be counted twice.
    known=completed*(1-hit)
    nll=(F.softplus(logits)*known+F.softplus(-logits)*hit).sum(1).mean()
    centers=(torch.arange(K,device=logits.device,dtype=logits.dtype)+.5)/K
    predicted=legacy_event_conditional_time(logits,centers)
    observed=hit.sum(1)
    mse=((predicted-actual/HORIZON).square()*observed).sum()/observed.sum().clamp_min(1)
    rmse=(mse+1e-10).sqrt()*(observed.sum()>0)
    return nll,rmse

def cohort(data,group,name):
    x,m,a,b=tensors(data,group,name if name in ('LSTM','TimesNet') else 'Proposed')
    t=torch.as_tensor(data[group+'_u'],dtype=torch.float32,device=x.device)
    return x,m,(a==1).float(),b,t

def model_for(name,d,train=None):
    if name in ('V1','TimesNet','LSTM'):
        return build('Proposed' if name=='V1' else name,d)
    from scania import make_model
    return make_model(name,d,train)

def forward(net,name,x,m,offset):
    proposed=name.startswith('V')
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=proposed):
        out=net(x,padding_mask=m,**({'raw_x':x} if proposed else {}))
    return out,out['hazard_logits'].float()+offset

def fit(name,outdir,seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    data=np.load(PILOT/'development.npz')
    tr=cohort(data,'train',name)
    va=cohort(data,'val',name)
    u,e=data['val_u'],data['val_event']
    net=model_for(name,data['train_x'].shape[-1],tr[0]).cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    proposed=name.startswith('V')
    print(name,'seed',seed,'params',sum(p.numel() for p in params),'training',len(tr[0]),'validation',len(u))
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01 if proposed else .001)
    negatives=(tr[2]*(1-tr[3])).sum(0)
    offset=((tr[3].sum(0)+.5)/(negatives+.5)).log()
    gen=torch.Generator(device='cuda').manual_seed(seed)
    best=-1.
    for epoch in range(1,13):
        start=time.monotonic()
        net.train()
        if proposed:
            net.sem_encoder.backbone.eval()
        parts=[]
        for j,idx in enumerate(torch.randperm(len(tr[0]),device='cuda',generator=gen).split(BATCH)):
            x,m,a,b,t=[v[idx] for v in tr]
            optimizer.zero_grad(set_to_none=True)
            out,logits=forward(net,name,x,m,offset)
            nll,rmse=objective(logits,a,b,t)
            route=out.get('loss_route',nll.new_zeros(()))
            loss=nll+.5*rmse+route
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            parts.append(torch.stack([nll,rmse,route]).detach()*len(idx))
            if epoch==1 and j in (0,9):
                print('batch',j+1,'loss',float(loss.detach()),'seconds',round(time.monotonic()-start,2))
        net.eval()
        rates,top,teachers=[],[],[]
        with torch.no_grad(),validation_periods(net,tr,name) as periods:
            for x,m in zip(va[0].split(BATCH),va[1].split(BATCH)):
                out,logits=forward(net,name,x,m,offset)
                rates.append(logits)
                if proposed:
                    top.append(out['top1'])
                    teachers.append(out['teacher_target'])
            z=torch.cat(rates)
            vnll,vrmse=objective(z,*va[2:])
            surv=F.logsigmoid(-z.double()).cumsum(1).exp().cpu().numpy()
        assert np.isfinite(surv).all()
        c=score(u,e,1-surv[:,-1])
        details={}
        if proposed:
            for key,vals in [('router',top),('teacher',teachers)]:
                details[key]=torch.cat(vals).cpu().numpy()
        print(name,epoch,'train (NLL, RMSE/120, route)',(torch.stack(parts).sum(0)/len(tr[0])).cpu().numpy().round(5),
              'val',round(float(vnll),6),round(float(vrmse),6),'C',round(c,6),'sec',round(time.monotonic()-start,2))
        for key,v in details.items():
            print(key,np.bincount(v,minlength=3))
        if c>best:
            best,best_epoch=c,epoch
            state={k:v.cpu() for k,v in net.state_dict().items() if not k.startswith('sem_encoder.backbone.')}
            torch.save(dict(epoch=epoch,offset=offset.cpu(),state=state,periods=periods,seed=seed),outdir/(name+'.pt'))
            np.savez(outdir/(name+'.npz'),id=data['val_id'],S=surv,epoch=epoch,**details)
        if epoch>=6 and epoch-best_epoch>=3:
            break
    print('finished',name,best_epoch,best)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,default=HERE/'run42')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for name in args.models:
        if (args.out/(name+'.npz')).exists(): raise FileExistsError(name)
        fit(name,args.out,args.seed)
        torch.cuda.empty_cache()

