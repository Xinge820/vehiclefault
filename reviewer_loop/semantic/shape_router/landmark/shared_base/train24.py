"""Direct supervision for the existing shared task MLP. No second inference head."""
from base24 import *
from train20 import schedule,groups,Split,cat
import random,time,hashlib


def base_logits(net,h,w,offset):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda):
        pool=(h.reshape(*w.shape,-1)*w.unsqueeze(-1)).sum(1)
        return net.head_hazard(pool).float()+offset


def objective(full,base,route):
    return .8*full+.2*base+route


@torch.no_grad()
def evaluate(model,d,entry):
    net=model.net
    net.eval()
    ctx,target=batches.aligned(d,entry)
    logits,routes,bases=[],[],[]
    x,m=d['patch']
    for p,v,c in zip(x.split(128),m.split(128),ctx.split(128)):
        buf=[]
        handle=net.moe.backbone.register_forward_hook(lambda mod,args,h:buf.extend([args[0],h]))
        try:out,z=adapter.forward(net,p,v,model.offset,c)
        finally:handle.remove()
        route=out['top1'].flatten()
        shared=base_logits(net,buf[1],out['pool_weights'],model.offset)
        bases.append(shared)
        vals=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for j in range(3):
                prob=p.new_zeros(len(buf[0]),3)
                prob[:,j]=1
                h=net.moe.forward_routed(buf[0],prob).reshape(len(p),8,-1)
                pool=(h*out['pool_weights'].unsqueeze(-1)).sum(1)
                vals.append(net.head_hazard(pool).float()+model.offset)
            # Confirm bypassing the residual exactly reproduces a zero adapter.
            old_scale=net.moe.scaling
            try:
                net.moe.scaling=0.
                bypass=net.moe.forward_routed(buf[0],prob)
            finally:net.moe.scaling=old_scale
            torch.testing.assert_close(shared,base_logits(net,bypass,out['pool_weights'],model.offset),rtol=0,atol=0)
        matrix=torch.stack(vals,1)
        torch.testing.assert_close(matrix[torch.arange(len(p),device=p.device),route],z,atol=1e-6,rtol=0)
        logits.append(matrix)
        routes.append(route)
    return dict(base=torch.cat(bases).cpu().numpy(),forced=torch.cat(logits).cpu().numpy(),router=torch.cat(routes).cpu().numpy(),
                target=target.cpu().numpy(),id=d['id'],age=d['age'])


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
    params=Window(net).params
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
        z0=base_logits(net,split.h,out['pool_weights'],model.offset)
        def task(values):
            return b.dual.b.horizon_loss(values,d['t'][ix],d['e'][ix],edges).objective(regression_weight=weight)
        full,base_task=task(z),task(z0)
        loss=objective(full,base_task,out['loss_route'])
        terms.append(dict(seed=i,step=step,schedule=k,full=float(full.detach()),base=float(base_task.detach()),
                          route=float(out['loss_route'].detach()),total=float(loss.detach())))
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
    pd.DataFrame(terms).to_csv(dest/'terms.csv',index=False)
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
    ref=json.loads((prev.path('Plain',i)/'verified.json').read_text())
    assert all(ref[k]==summary[k] for k in ['initial','sha','source','orders','weight'])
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


def replay(model,rows,ctx,i,arm):
    dest=ROOT/f'runs/{arm}/run{i}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'verified.json').exists():return
    start(model,i)
    if arm=='Plain':
        ck=torch.load(prev.path(arm,i)/'net.pt',weights_only=True,map_location='cpu')
        missing=model.net.load_state_dict(ck['state'],strict=False)
        assert not missing.unexpected_keys and all(k.startswith('sem_encoder.backbone.') for k in missing.missing_keys)
        assert b.dual.b.digest(Window(model.net).params)==ck['final']
    for k in KEYS[1:]:
        pred=evaluate(model,rows[k],ctx[k])
        z,r=prev.load(arm,i,k,rows[k])
        np.testing.assert_array_equal(pred['router'],r)
        np.testing.assert_array_equal(pred['forced'],z)
        np.savez(dest/(k+'.npz'),**pred)
    (dest/'verified.json').write_text(json.dumps(dict(seed=i,arm=arm,replayed=True)))
    print('Exact',i,arm,flush=True)


def run(model,rows,ctx,weight,sha):
    for i in SEEDS:
        for arm in ['Anchor','Plain']:replay(model,rows,ctx,i,arm)
        for arm in ARMS:train(model,rows,ctx,weight,sha,i,arm)


if __name__=='__main__':run(*prepare())
