"""Fit and replay SGS-MoE on the frozen B2 development prefixes."""
import os,sys,random,time,json,hashlib
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from eq24 import base,digest
from horizon_loss import horizon_loss
torch.backends.cuda.matmul.allow_tf32=True
SEEDS=[42,1,2]

def grid_for(u,e,arm):
    if arm=='H120':
        return np.arange(12.,121.,12.)
    assert arm=='full'
    return np.unique(np.r_[np.quantile(u[e],np.arange(1,50)/50),u.max()])

def model(width,k,train=None):
    net=base.model_for('V2',width,train)
    if net.head_hazard.out_features!=k:
        net.head_hazard=torch.nn.Linear(net.head_hazard.in_features,k)
    return net.cuda()

def score(s,u,e,edges,arm):
    risk=(1-s[:,-1]) if arm=='H120' else -trapezoid(np.c_[np.ones(len(s)),s],np.r_[0.,edges],axis=1)
    ev=e & (u<=edges[-1])
    pair=u[ev,None]<u[None,:]
    delta=risk[ev,None]-risk[None,:]
    return float(((delta[pair]>0)+.5*(delta[pair]==0)).mean())

@torch.no_grad()
def evaluate(net,va,offset):
    net.eval()
    scores=[]; expert=[]; teacher=[]
    for x,m in zip(va[0].split(base.BATCH),va[1].split(base.BATCH)):
        out,z=base.forward(net,'V2',x,m,offset)
        scores.append(F.logsigmoid(-z.double()).cumsum(1).exp())
        expert.append(out['top1'])
        teacher.append(out['teacher_target'])
    S,r,t=[torch.cat(g).cpu().numpy() for g in (scores,expert,teacher)]
    assert np.isfinite(S).all() and (np.diff(S,axis=1)<=0).all()
    return S,r,t

def run(d,tr,va,arm,seed,width,hash_id):
    dest=HERE/'fits'/arm/f'run{seed}'
    marker=dest/'verified.json'
    if marker.exists():
        assert json.loads(marker.read_text())['data_sha256']==hash_id
        return
    dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    grid=grid_for(d['train_u'],d['train_event'],arm)
    net=model(width,len(grid),tr[0])
    params=[p for p in net.parameters() if p.requires_grad]
    edges=torch.as_tensor(grid,device='cuda',dtype=torch.float32)
    duration=tr[4]
    repaired=torch.tensor(d['train_event'],device='cuda',dtype=torch.bool)
    pos=torch.searchsorted(edges,duration.contiguous())
    hit=(pos[:,None]==torch.arange(len(grid),device='cuda'))&repaired[:,None]
    known=(duration[:,None]>=edges)&~hit
    assert int(hit.sum())==int((d['train_event']&(d['train_u']<=grid[-1])).sum())
    offset=((hit.sum(0)+.5)/(known.sum(0)+.5)).log()
    opt=torch.optim.AdamW(params,lr=1.e-4,weight_decay=.01)
    generator=torch.Generator(device='cuda').manual_seed(seed)
    meta=dict(arm=arm,seed=seed,width=width,ntrain=len(duration),nval=len(va[0]),edges=grid.tolist(),
              initial=digest(params),data_sha256=hash_id,orders=[],history=[])
    print('BEGIN',arm,seed,len(grid),grid[-1],len(duration),len(va[0]),flush=True)
    best=-1
    for ep in range(1,13):
        start=time.monotonic()
        net.train(); net.sem_encoder.backbone.eval()
        order=torch.randperm(len(duration),device='cuda',generator=generator)
        meta['orders'].append(digest([order]))
        for idx in order.split(base.BATCH):
            opt.zero_grad(set_to_none=True)
            out,z=base.forward(net,'V2',tr[0][idx],tr[1][idx],offset)
            loss=horizon_loss(z,duration[idx],repaired[idx],edges).objective(route=out['loss_route'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        s,r,t=evaluate(net,va,offset)
        c=score(s,d['val_u'],d['val_event'],grid,arm)
        print(arm,seed,'epoch',ep,'selection',round(c,6),'sec',round(time.monotonic()-start,1),flush=True)
        meta['history'].append(c)
        if c>best:
            best=c; selected=ep
            state={k:v.cpu() for k,v in net.state_dict().items() if not k.startswith('sem_encoder.backbone.')}
            torch.save(dict(state=state,offset=offset.cpu(),age_schedule='B2',seed=seed,epoch=ep,
                            edges=grid.tolist(),width=width),dest/'model.pt')
            np.savez(dest/'val.npz',S=s,id=d['val_id'],age=d['val_age'],router=r,teacher=t,edges=grid,epoch=ep)
        if ep>=6 and ep-selected>=3: break
    del opt,net,params,loss,out,z
    torch.cuda.empty_cache()
    ck=torch.load(dest/'model.pt',map_location='cpu',weights_only=True)
    net=model(width,len(grid))
    missing,extra=net.load_state_dict(ck['state'],strict=False)
    assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
    s,r,t=evaluate(net,va,ck['offset'].cuda())
    saved=np.load(dest/'val.npz')
    np.testing.assert_array_equal(saved['id'],d['val_id'])
    np.testing.assert_array_equal(saved['router'],r)
    np.testing.assert_array_equal(saved['teacher'],t)
    np.testing.assert_allclose(saved['S'],s,rtol=1e-4,atol=1e-5)
    meta.update(epoch=selected,best=best,replay_max=float(abs(s-saved['S']).max()))
    print('VERIFIED',arm,seed,selected,best,meta['replay_max'])
    marker.write_text(json.dumps(meta,indent=2))

if __name__=='__main__':
    file=HERE/'data/development.npz'
    h=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file) as d:
        width=d['train_x'].shape[-1]
        assert set(d['train_id']).isdisjoint(d['val_id'])
        tr=base.cohort(d,'train','V2')
        va=base.cohort(d,'val','V2')
        for seed in SEEDS:
            for arm in ('H120','full'):
                run(d,tr,va,arm,seed,width,h)
                torch.cuda.empty_cache()
