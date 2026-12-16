"""B26: paired supervision before or after the existing Top-1 residual."""
from base26 import *
from train24 import schedule,groups,Split,cat,evaluate,base_logits
from center25 import initialize
import random,time,hashlib


def targets26(rows):
    ids=np.concatenate([rows[k]['id'] for k in TRAIN])
    assert not np.intersect1d(ids,np.concatenate([rows[k]['id'] for k in KEYS])).size
    with np.load(ROOT.parent/'e12/views.npz') as v,np.load(ROOT.parent/'e0/auxiliary.npz') as u:
        for q in (u,v):np.testing.assert_array_equal(q['id'],ids)
        fold=v['fold']
        np.testing.assert_array_equal(fold,u['fold'])
        assert set(fold)==set(range(5))
        assert len(np.unique(np.stack([ids,fold],1),axis=0))==len(np.unique(ids))
        level=np.column_stack([v['z'].mean(2),u['z'].mean(1)]).mean(1)
    assert np.isfinite(level).all()
    y=torch.tensor(level,device='cuda',dtype=torch.float32)
    return dict(zip(TRAIN,y.split([len(rows[k]['id']) for k in TRAIN])))


def penalty(z,y):
    x=z.float().mean(1)
    return .05*(1-torch.nn.functional.cosine_similarity(x-x.mean(),y-y.mean(),dim=0))


def train(model,rows,ctx,weight,sha,i,arm,levels):
    dest=ROOT/'runs'/arm/f'run{i}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'verified.json').exists():return
    start(model,i)
    net=model.net
    tic=time.monotonic()
    base=source(i)
    meta=json.loads((base.parent/'verified.json').read_text())
    assert meta['sha']==sha and meta['regression_weight']==weight
    edges=torch.as_tensor(b.EDGES,dtype=torch.float32,device='cuda')
    torch.testing.assert_close(model.offset,b.offset_for(rows['train0'],edges))
    params=Window(net).params
    anchor=b.dual.b.digest(params)
    initialize(model,rows,ctx,i,dest)
    parts=groups(net)
    before={k:cat([p.detach() for p in ps]) for k,ps in parts.items()}
    assert sum(t.numel() for t in before.values())==meta['params']
    initial=b.dual.b.digest(params)
    split=Split(net)
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01)
    torch.manual_seed(i+10000)
    np.random.seed(i+10000)
    random.seed(i+10000)
    net.train()
    net.sem_encoder.backbone.eval()
    logs,terms=[],[]
    orders=hashlib.sha256()
    for step,(k,ix) in enumerate(schedule(rows,i)):
        d=rows[k]
        orders.update(ix.cpu().numpy().tobytes())
        x,m=d['patch']
        context,target=batches.aligned(d,ctx[k])
        n=d['dense'][1][ix].sum(1)
        opt.zero_grad(set_to_none=True)
        out,z=adapter.forward(net,x[ix],m[ix],model.offset,context[ix],target[ix])
        loss=b.dual.b.horizon_loss(z,d['t'][ix],d['e'][ix],edges).objective(
                    route=out['loss_route'],regression_weight=weight)
        scores=base_logits(net,split.h,out['pool_weights'],model.offset) if arm=='Shared' else z
        aux=penalty(scores,levels[k][ix])
        term=dict(seed=i,arm=arm,step=step,schedule=k,original=float(loss.detach()),aux=float(aux.detach()))
        if step%16==0:
            for label,part in [('main',loss),('extra',aux)]:
                gh,gb=torch.autograd.grad(part,(split.h,net.moe.lora_b),allow_unused=True,retain_graph=True)
                term[label+'_shared']=float(gh.float().norm())
                term[label+'_expert']=0. if gb is None else float(gb.float().norm())
                assert term[label+'_shared']>0 and ((gb is None)==(arm=='Shared' and label=='extra'))
            split.h.grad=None
            for edge in split.edges:edge.grad=None
        terms.append(term)
        loss=loss+aux
        loss.backward(retain_graph=True)
        obs=split.apply(out['top1'].detach(),n,False,step%8==0)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        value=float(loss.detach())
        for rec in obs:logs.append(dict(seed=i,arm=arm,step=step,schedule=k,loss=value,norm=float(norm),**rec))
        if step in (0,15,31,47,63):
            print(i,arm,step+1,round(value,6),round(time.monotonic()-tic,1),flush=True)
        del loss,z,out
    split.close()
    updates=[]
    for k,ps in parts.items():
        delta=(cat([p.detach() for p in ps])-before[k]).norm().item()
        assert delta>0,(k,delta)
        updates.append(dict(arm=arm,seed=i,layer=k,n=before[k].numel(),delta=delta))
    pd.DataFrame(terms).to_csv(dest/'terms.csv',index=False)
    pd.DataFrame(logs).to_csv(dest/'gradient.csv',index=False)
    pd.DataFrame(updates).to_csv(dest/'updates.csv',index=False)
    summary=dict(seed=i,arm=arm,mlp_lr=1e-5,sha=sha,initial=initial,orders=orders.hexdigest(),steps=len(logs)//5,
                 final=b.dual.b.digest(params),source=digest(base),weight=weight)
    assert summary['steps']==64
    plain=json.loads((prev.path('Plain',i)/'verified.json').read_text())
    assert plain['initial']==anchor
    summary['anchor']=anchor
    ref=json.loads((ROOT.parent/f'base_rate/runs/Center/run{i}/verified.json').read_text())
    assert all(ref[k]==summary[k] for k in ('initial','orders','sha','source','weight','anchor'))
    assert all(plain[k]==summary[k] for k in ('orders','sha','weight','source'))
    state=weights(net)
    torch.save(dict(**summary,state=state,offset=model.offset.cpu()),dest/'net.pt')
    # Reload all non-BGE weights before scoring. The BGE backbone is immutable.
    start(model,i)
    ck=torch.load(dest/'net.pt',weights_only=True,map_location='cpu')
    missing=net.load_state_dict(ck['state'],strict=False)
    assert not missing.unexpected_keys and all(k.startswith('sem_encoder.backbone.') for k in missing.missing_keys)
    assert b.dual.b.digest(params)==summary['final']
    for k in KEYS:
        pred=evaluate(model,rows[k],ctx[k])
        if k=='plan':
            S,info=batches.evaluate(net,rows[k],ctx[k],model.offset)
            r=pred['router']
            np.testing.assert_array_equal(r,info['router'].ravel())
            z=pred['forced'][np.arange(len(r)),r].astype(float)
            err=abs(S-np.exp(-np.logaddexp(0,z).cumsum(1))).max()
            assert err<1e-6
            summary['replay']=float(err)
        np.savez(dest/(k+'.npz'),**pred)
    (dest/'verified.json').write_text(json.dumps(summary,indent=2))
    print('Verified',i,arm,round(time.monotonic()-tic,1),flush=True)


def run(model,rows,ctx,weight,sha):
    levels=targets26(rows)
    for i in SEEDS:
        for arm in ARMS:train(model,rows,ctx,weight,sha,i,arm,levels)


if __name__=='__main__':run(*prepare())
