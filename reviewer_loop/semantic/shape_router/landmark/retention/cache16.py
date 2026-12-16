"""Extract in-order representations for probing. Labels never enter the forward pass."""
from base16 import *


@torch.no_grad()
def capture(model,d,ctx):
    net=model.net
    x,m=d['patch']
    rows=[]
    for p,v,c in zip(x.split(128),m.split(128),ctx.split(128)):
        call={}
        def capture_fusion(module,args,y):
            call.update(global_=args[0],local=args[1],dual=y[0])
        def capture_shared(module,args,y):
            call['fused']=args[0].reshape(len(p),8,-1)
        def capture_hidden(module,args,y):
            call['hidden']=args[0].reshape(len(p),8,-1)
        handles=[module.register_forward_hook(hook) for module,hook in
                 [(net.rformer.fusion_layer,capture_fusion),(net.moe.backbone,capture_shared),
                  (net.moe.backbone.net[3],capture_hidden)]]
        try:
            out,z=adapter.forward(net,p,v,model.offset,c)
        finally:
            for h in handles:h.remove()
        assert out['teacher_target'] is None
        w=out['pool_weights'][:,:,None]
        row={key:(h.float()*w).sum(1) for key,h in call.items()}
        row['patches']=call['fused']
        row['route']=out['top1'].flatten()
        row['z']=z
        rows.append(row)
    return {j:torch.cat([q[j] for q in rows]).cpu() for j in rows[0]}


def run():
    rows,_,_,_,sha=b.prepare()
    context=cache_for('parts',rows,'cuda')
    model=None
    for i in SEEDS:
        root=CACHE/f'run{i}'
        root.mkdir(exist_ok=True,parents=True)
        meta=json.loads((fit.CACHE/f'run{i}/cache.json').read_text())
        assert digest(source(i))==meta['source'] and meta['data']==sha
        done=root/'done.json'
        if done.exists():
            assert json.loads(done.read_text())['source']==meta['source']
            continue
        if model is None:
            model=Model('Parts',i)
            print(model.net.moe.backbone,flush=True)
        else:model.load(i)
        files={}
        for k in TRAIN+KEYS:
            a=capture(model,rows[k],context[k]['context'])
            ref,d=fit.read(i,k,meta)
            assert torch.equal(ref['r'],a.pop('route')) and torch.equal(ref['z'],a.pop('z'))
            path=root/f'{k}.pt'
            torch.save(dict(**a,ids=ref['ids'],age=ref['age']),path)
            files[k]=digest(path)
            print(i,k,a['patches'].dtype,flush=True)
        done.write_text(json.dumps(dict(source=meta['source'],files=files)))


if __name__=='__main__':run()
