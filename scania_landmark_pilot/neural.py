"""Pilot with the project's three sequence architectures and the same piecewise-exponential objective."""
import random, time, sys
from types import SimpleNamespace as NS
import torch
import numpy as np
from survey import HERE,ROOT
from prepare import LENGTH,HORIZON
sys.path.insert(0,str(ROOT/'src/baselines/scania'))
K=10
DELTA=HORIZON/K
EPOCHS=6
BATCH=128

def targets(u,event):
    # Fraction of each 12-unit interval observed. Right endpoints belong to the preceding interval.
    exposure=np.clip((u[:,None]-DELTA*np.arange(K))/DELTA,0,1)
    hit=np.zeros_like(exposure)
    ok=event & (u<=HORIZON)
    hit[np.flatnonzero(ok),np.searchsorted(DELTA*np.arange(1,K+1),u[ok])]=1
    assert np.allclose(exposure.sum(1)*DELTA,np.minimum(u,HORIZON))
    return exposure,hit

def score(u,e,risk):
    events=e & (u<=HORIZON)
    pairs=u[events,None]<u[None,:]
    diff=risk[events,None]-risk[None,:]
    return ((diff[pairs]>0).mean()+.5*(diff[pairs]==0).mean())

def build(name,d):
    if name=='Proposed':
        from src.model_pooling import ScaniaFaultModel
        cfg=NS(model=str(ROOT/'checkpoints/shared/bge-m3'),pooling='cls',max_len=256,reprog_heads=4,
               reprog_dropout=.1,router_scale=20.,num_experts=3,print_every=0)
        return ScaniaFaultModel(NS(task='survival',num_surv_bins=K,patch_len=4,input_channels=d,
            d_model=256,nhead=4,num_layers=2,bge_cfg=cfg,moe_hidden=512,moe_out=256,moe_layers=2,
            moe_dropout=.2,lora_r=16,lora_alpha=128,num_experts=3))
    if name=='LSTM':
        from exp.run_scania_svm_rnn_baselines_update import RNNSurvivalModel
        return RNNSurvivalModel(d,128,2,.3,K,'lstm')
    if name=='TimesNet':
        from exp.run_scania_update import TimesNetSurvModel
        return TimesNetSurvModel(NS(d_model=64,d_ff=128,e_layers=2,top_k=5,num_kernels=6,
                     dropout=.3,embed='timeF',freq='h'),d,LENGTH,K)
    raise ValueError(name)

def tensors(data,group,name):
    def tensor(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    a,b=targets(data[group+'_u'],data[group+'_event'])
    x=tensor(data[group+'_x'])
    n=tensor(data[group+'_timing'][:,0]).long()
    ix=torch.arange(LENGTH,device='cuda')[None,:]
    if name=='Proposed':
        # Project convention: -99 left padding, chronological 4-readout patches.
        src=ix+n[:,None]-LENGTH
        x=x[torch.arange(len(x),device='cuda')[:,None],src.clamp(min=0)]
        x=x.masked_fill((src<0).unsqueeze(-1),-99.)
        x=x.reshape(len(x),LENGTH//4,4,-1).transpose(2,3).contiguous()
        mask=(src>=0).reshape(len(x),-1,4).any(-1)
    else:
        mask=ix<n[:,None]
    return x,mask.long(),tensor(a),tensor(b)

from contextlib import contextmanager
from unittest.mock import patch

@contextmanager
def validation_periods(net,tr,name):
    # The project TimesNet averages FFT magnitudes over a batch. Estimate frequencies on
    # train inputs only so a validation prediction never depends on other held-out vehicles.
    if name!='TimesNet':
        yield []
        return
    from models import TimesNet
    indices=[]
    def capture(x,k):
        spectrum=torch.fft.rfft(x,dim=1).abs().mean(-1)
        top=spectrum.mean(0)[1:].topk(k).indices+1
        indices.append(top.detach().cpu())
        return (x.shape[1]//top).cpu().numpy(),spectrum[:,top]
    with torch.no_grad(),patch.object(TimesNet,'FFT_for_Period',capture):
        net(tr[0][:512],padding_mask=tr[1][:512])
    assert len(indices)==net.backbone.layer
    i=0
    def frozen(x,k):
        nonlocal i
        top=indices[i%len(indices)]
        i+=1
        return (x.shape[1]//top).numpy(),torch.fft.rfft(x,dim=1).abs().mean(-1)[:,top.to(x.device)]
    with patch.object(TimesNet,'FFT_for_Period',frozen):
        yield indices

def fit(name):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    data=np.load(HERE/'development.npz')
    tr=tensors(data,'train',name)
    va=tensors(data,'val',name)
    u,e=data['val_u'],data['val_event']
    proposed=name=='Proposed'
    net=build(name,data['train_x'].shape[-1]).cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    print(name,'parameters',sum(p.numel() for p in params),'training',len(tr[0]),'validation',len(u))
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01 if proposed else .001)
    offset=((tr[3].sum(0)+.5)/tr[2].sum(0)).log()
    gen=torch.Generator(device='cuda').manual_seed(42)
    def step(batch,training):
        x,m,exposure,hit=batch
        with torch.set_grad_enabled(training),torch.autocast('cuda',dtype=torch.bfloat16,enabled=proposed):
            out=net(x,padding_mask=m,**({'raw_x':x} if proposed else {}))
            log_rate=out['hazard_logits'].float()+offset
            rate=log_rate.exp()
            loss=(exposure*rate-hit*log_rate).sum(1).mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss+out.get('loss_route',0.)).backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optimizer.step()
        return loss.detach(),rate.detach(),out.get('top1'),out.get('teacher_target')
    best=-1.
    for epoch in range(1,EPOCHS+1):
        tic=time.monotonic()
        net.train()
        if proposed:
            net.sem_encoder.backbone.eval()
        losses=[]
        for j,idx in enumerate(torch.randperm(len(tr[0]),device='cuda',generator=gen).split(BATCH)):
            loss,*_=step([a[idx] for a in tr],True)
            losses.append(loss*len(idx))
            if epoch==1 and j in (0,9,49):
                print(name,'step',j+1,'NLL',float(loss),'sec',round(time.monotonic()-tic,2),
                      'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        net.eval()
        with validation_periods(net,tr,name) as periods:
            outputs=[step([a[i:i+BATCH] for a in va],False) for i in range(0,len(u),BATCH)]
        rates=torch.cat([r[1] for r in outputs]).cpu().numpy().astype(float)
        assert np.isfinite(rates).all()
        survival=np.exp(-np.cumsum(rates,axis=1))
        c=score(u,e,1-survival[:,-1])
        val_loss=sum(float(r[0])*len(r[1]) for r in outputs)/len(u)
        print(name,epoch,'train/val NLL',round(float(sum(losses))/len(tr[0]),6),round(val_loss,6),
              'C',round(c,6),'sec',round(time.monotonic()-tic,2))
        if proposed:
            for col in [2,3]:
                print(['router','teacher'][col-2],torch.cat([r[col] for r in outputs]).bincount(minlength=3).tolist())
        if c>best:
            best,best_epoch=c,epoch
            state={k:v.cpu() for k,v in net.state_dict().items() if not k.startswith('sem_encoder.backbone.')}
            torch.save(dict(epoch=epoch,offset=offset.cpu(),state=state,periods=periods),HERE/(name+'.pt'))
            np.savez(HERE/(name+'.npz'),id=data['val_id'],S=survival,epoch=epoch)
    print('finished',name,best_epoch,best)

if __name__=='__main__':
    for name in sys.argv[1:]:
        fit(name)

