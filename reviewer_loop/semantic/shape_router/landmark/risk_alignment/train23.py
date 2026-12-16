"""Joint continuation, reusing the B20 batch/evaluation and B22 parameter audit."""
from base23 import *
from mod22 import attach,detach
from train22 import schedule,evaluate,groups,Split,cat
from loss23 import matched_rank
import random,time,hashlib


def train(model,rows,ctx,weight,sha,i,arm):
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
    initial=b.dual.b.digest(Window(net).params)
    ref=json.loads((prev.path('Plain',i)/'verified.json').read_text())
    assert ref['initial']==initial
    with np.load(ROOT.parent/f'fusion/runs/Gain/run{i}/scaling.npz') as q:
        mean=torch.tensor(q['mean'])
    torch.manual_seed(i+22000)
    handle=attach(net,mean,'FiLM') if arm=='RankFiLM' else None
    params=Window(net).params
    parts=groups(net)
    before={k:cat([p.detach() for p in ps]) for k,ps in parts.items()}
    assert sum(t.numel() for t in before.values())==meta['params']+(524800 if handle is not None else 0)
    split=Split(net)
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01)
    torch.manual_seed(i+10000)
    np.random.seed(i+10000)
    random.seed(i+10000)
    net.train()
    net.sem_encoder.backbone.eval()
    logs,exposure=[],[]
    assert edges.tolist()==list(range(12,121,12))
    orders=hashlib.sha256()
    for step,(k,ix) in enumerate(schedule(rows,i)):
        d=rows[k]
        orders.update(ix.cpu().numpy().tobytes())
        x,m=d['patch']
        context,target=batches.aligned(d,ctx[k])
        n=d['dense'][1][ix].sum(1)
        opt.zero_grad(set_to_none=True)
        out,z=adapter.forward(net,x[ix],m[ix],model.offset,context[ix],target[ix])
        t,e=d['t'][ix],d['e'][ix]
        parts_loss=b.dual.b.horizon_loss(z,t,e,edges)
        primary=parts_loss.objective(route=out['loss_route'],regression_weight=weight)
        route=out['top1'].detach().flatten()
        rank,count=matched_rank(parts_loss.capped_time,t,e,route,n)
        loss=primary+.03*rank
        mid=(route==1)&(n>=13)&(n<=24)
        exposure.append(dict(arm=arm,seed=i,step=step,schedule=k,base=float(primary.detach()),
            rank=float(rank.detach()),pairs=int(count.sum()),earlier=int((count>0).sum()),
            mid_pairs=int(count[mid].sum()),mid_earlier=int((count[mid]>0).sum())))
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
    pd.DataFrame(exposure).to_csv(dest/'exposure.csv',index=False)
    updates=[]
    for k,ps in parts.items():
        delta=(cat([p.detach() for p in ps])-before[k]).norm().item()
        assert delta>0,(k,delta)
        updates.append(dict(arm=arm,seed=i,layer=k,n=before[k].numel(),delta=delta))
    pd.DataFrame(logs).to_csv(dest/'gradient.csv',index=False)
    pd.DataFrame(updates).to_csv(dest/'updates.csv',index=False)
    summary=dict(seed=i,arm=arm,sha=sha,initial=initial,orders=orders.hexdigest(),steps=len(logs)//5,
                 final=b.dual.b.digest(params),source=digest(base),weight=weight)
    assert summary['steps']==64
    state=weights(net)
    torch.save(dict(**summary,state=state,offset=model.offset.cpu()),dest/'net.pt')
    # Reload all non-BGE weights before scoring. The BGE backbone is immutable.
    assert summary['orders']==ref['orders']
    if handle is not None:detach(net,handle)
    start(model,i)
    handle=attach(net,mean,'FiLM') if arm=='RankFiLM' else None
    params=Window(net).params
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
    if handle is not None:detach(net,handle)
    (dest/'verified.json').write_text(json.dumps(summary,indent=2))
    print('Verified',i,arm,round(time.monotonic()-tic,1),flush=True)


def run(model,rows,ctx,weight,sha):
    for i in SEEDS:
        for arm in ARMS:train(model,rows,ctx,weight,sha,i,arm)


if __name__=='__main__':run(*prepare())
