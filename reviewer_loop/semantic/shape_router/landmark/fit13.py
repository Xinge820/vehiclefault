"""Matched B10 training with opt-in E12 shape supervision. No follow-up features."""
import argparse
import random
import time
import torch
from data13 import HERE,CACHE,TRAIN,KEYS,np,pd,json,hashlib,digest
import fit10
from fit10 import b,SEEDS,FIRST,Window,restore,weights
from reviewer_loop.semantic.shape_router import adapter,batches

ARMS={'Parts':('parts','shape'),'Other':('parts','other'),
      'Score':('score','shape'),'Original':('parts','original')}


def cache_for(mode,rows,device):
    ref=pd.read_csv(HERE/'inputs.csv').set_index(['mode','schedule'])
    cache={}
    for k,d in rows.items():
        with np.load(CACHE/f'{mode}_{k}.npz') as f:
            ids,age,ctx,y=(f[j] for j in ('id','age','x','y'))
        assert digest(ids,age,ctx,y)==ref.loc[(mode,k),'digest']
        cache[k]=dict(ids=ids,age=age,context=torch.from_numpy(ctx).to(device),
                      target=torch.from_numpy(y).to(device))
        batches.aligned(d,cache[k])
    return cache


def stamp(arm):
    mode,text=ARMS[arm]
    inputs=pd.read_csv(HERE/'inputs.csv')
    bank=json.dumps(adapter.BANK.get(text,text)).encode()
    return dict(mode=mode,text=text,bank=hashlib.sha256(bank).hexdigest(),
                teacher=hashlib.sha256((CACHE/'teacher.joblib').read_bytes()).hexdigest(),
                cache=hashlib.sha256(''.join(inputs.loc[inputs['mode']==mode,'digest']).encode()).hexdigest())


def save(arm,seed,k,d,S,info):
    dest=HERE/'predictions'/arm/f'run{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/(k+'.npz')
    with np.load(fit10.HERE/'predictions/Coord'/f'run{seed}'/path.name) as ref:
        for field in ['id','age']:
            np.testing.assert_array_equal(ref[field],d[field])
    b.a.areas(S,b.EDGES)
    if path.exists():
        with np.load(path) as old:
            np.testing.assert_allclose(S,old['S'],atol=1e-6,rtol=0)
            for name,x in info.items():
                np.testing.assert_array_equal(x,old[name])
    else:
        np.savez(path,id=d['id'],age=d['age'],S=S,**info)


def fit(arm,seed,cache,rows,center,scale,weight,sha):
    ref=fit10.record('Coord',seed)
    assert sha==ref['sha'] and weight==ref['regression_weight']
    root=HERE/'models'/arm/f'run{seed}'
    root.mkdir(exist_ok=True,parents=True)
    hist=root/'history.json'
    tr,va=rows['train0'],rows['plan']
    edges=torch.tensor(b.EDGES,dtype=torch.float32,device='cuda')
    offset=b.offset_for(tr,edges)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    net,init=fit10.make('Coord',tr,center,scale,not hist.exists())
    mode,text=ARMS[arm]
    config=stamp(arm)
    if not hist.exists():
        shared=b.dual.b.digest([p for p in net.parameters() if p.requires_grad])
        assert init==ref['init'] and shared==ref['initial']
    # Installing the extra projection must not shift the original dropout stream.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        adapter.install(net,mode,text)
    if not hist.exists():
        if (root/'model.pt').exists():
            raise FileExistsError(root)
        win=Window(net)
        opt=torch.optim.AdamW(win.params,lr=.0001,weight_decay=.01)
        meta=dict(arm=arm,seed=seed,sha=sha,regression_weight=weight,init=init,
                  orders=[],history=[],best=-1.,config=config,shared=shared,
                  params=sum(p.numel() for p in win.params),initial=b.dual.b.digest(win.params))
        assert meta['params']==ref['params']+net.shape_query.weight.numel()
        for epoch in range(1,13):
            tic=time.monotonic()
            key=TRAIN[(epoch-1)%4]
            d=rows[key]
            x,m=d['patch']
            ctx,target=batches.aligned(d,cache[key])
            net.train()
            net.sem_encoder.backbone.eval()
            order=torch.randperm(len(x),device='cuda',generator=gen)
            meta['orders'].append(b.dual.b.digest([order]))
            for idx in order.split(128):
                opt.zero_grad(set_to_none=True)
                out,z=adapter.forward(net,x[idx],m[idx],offset,ctx[idx],target[idx])
                obj=b.dual.b.horizon_loss(z,d['t'][idx],d['e'][idx],edges)
                loss=obj.objective(route=out['loss_route'],regression_weight=weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(win.params,1.,error_if_nonfinite=True)
                opt.step()
            with win.mean():
                S,info=batches.evaluate(net,va,cache['plan'],offset)
                value=float(b.a.simple(1-S[:,-1],va['u'],va['event']))
                meta['history'].append(value)
                if value>meta['best']:
                    meta.update(best=value,epoch=epoch)
                    torch.save(dict(arm=arm,seed=seed,sha=sha,epoch=epoch,offset=offset.cpu(),
                                    center=center.cpu(),scale=scale.cpu(),state=weights(net),
                                    config=config),root/'model.pt')
                    np.savez(root/'plan.npz',S=S,id=va['id'],**info)
            print(arm,seed,epoch,round(value,6),round(time.monotonic()-tic,1),flush=True)
            if epoch>=6 and epoch-meta['epoch']>=3:
                break
        hist.write_text(json.dumps(meta,indent=2))
        del win,opt,out,z,loss
    meta=json.loads(hist.read_text())
    ck=b.dual.checkpoint(root)
    assert ck['config']==meta['config']==config and ck['sha']==meta['sha']==sha
    assert ck['arm']==arm==meta['arm'] and ck['seed']==seed==meta['seed']
    assert ck['epoch']==meta['epoch']==1+np.argmax(meta['history'])
    for key,v in [('center',center),('scale',scale),('offset',offset)]:
        torch.testing.assert_close(ck[key],v.cpu(),rtol=0,atol=0)
    n=min(len(ref['orders']),len(meta['orders']))
    assert n>=6 and ref['orders'][:n]==meta['orders'][:n]
    restore(net,True,ck)
    for k in KEYS:
        S,info=batches.evaluate(net,rows[k],cache[k],offset)
        if k=='plan':
            with np.load(root/'plan.npz') as v:
                np.testing.assert_array_equal(va['id'],v['id'])
                np.testing.assert_allclose(v['S'],S,atol=1e-6,rtol=0)
                for j in info:
                    np.testing.assert_array_equal(info[j],v[j])
                meta['replay_max']=float(abs(S-v['S']).max())
        save(arm,seed,k,rows[k],S,info)
    (root/'verified.json').write_text(json.dumps(meta,indent=2))
    print('Verified',arm,seed,meta['epoch'],meta['replay_max'],flush=True)


def run(arms,seeds):
    data=b.prepare()
    for arm in arms:
        cache=cache_for(ARMS[arm][0],data[0],'cuda')
        for seed in (seeds if seeds else FIRST if arm=='Other' else SEEDS):
            fit(arm,seed,cache,*data)
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['Parts','Other'])
    p.add_argument('--seeds',nargs='+',choices=SEEDS,type=int)
    args=p.parse_args()
    run(args.arms,args.seeds)
