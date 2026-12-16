"""Training-only inspection augmentation. B2 offset, loss, evaluation and stopping rule."""
from fit_b3 import ROOT,B2,fit,load_data
import hashlib, random, time, json
import numpy as np
import torch
from train_b2 import model, evaluate, score, grid_for, digest, base, horizon_loss
HERE=ROOT/'rotate'

def run(d,tr,va,arm,seed,width,hash_id,calendars):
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
        tr,repaired=calendars[(ep-1)%len(calendars)]
        duration=tr[4]
        meta.setdefault('training_n',[]).append(len(duration))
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
            torch.save(dict(state=state,offset=offset.cpu(),age_schedule='B2-eval-rotate-train',seed=seed,epoch=ep,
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

def main():
    d,h=load_data(False)
    digest_all=hashlib.sha256(bytes.fromhex(h))
    train=base.cohort(d,'train','V2')
    val=base.cohort(d,'val','V2')
    calendars=[(train,torch.as_tensor(d['train_event'],device='cuda',dtype=torch.bool))]
    for j in range(1,4):
        path=ROOT/'calendar'/f'fold{j}.npz'
        digest_all.update(path.read_bytes())
        with np.load(path) as fold:
            ids=fold['train_id']
            assert len(np.unique(ids))==len(ids) and set(ids).isdisjoint(d['val_id'])
            tr=base.cohort(fold,'train','V2')
            event=torch.as_tensor(fold['train_event'],device='cuda',dtype=torch.bool)
            calendars.append((tr,event))
    for seed in fit.SEEDS:
        run(d,train,val,'H120',seed,d['train_x'].shape[-1],digest_all.hexdigest(),calendars)
        torch.cuda.empty_cache()

if __name__=='__main__':
    main()
