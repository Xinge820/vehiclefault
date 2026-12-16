"""End-to-end TimesNet continuations, same 64 batches and auxiliary data as SGS."""
from train26 import targets26,penalty,schedule,hashlib,random
from base26 import *
import predict10


@torch.no_grad()
def curves(base,d):
    with patch.object(predict10.predict7,'TIMES','Times9'):
        return base.timesnet(*d['dense'])


def train(rows,center,scale,weight,sha,levels,i,arm):
    dest=ROOT/f'runs/{arm}/run{i}'
    dest.mkdir(parents=True,exist_ok=True)
    marker=dest/'verified.json'
    if marker.exists():return
    src=predict10.source('Times9',i)
    base=predict10.Model('Times9',i).base
    origin=src/f'models/Times9/run{i}'
    meta=json.loads((origin/'verified.json').read_text())
    assert meta['sha']==sha and meta['regression_weight']==weight
    net=base.net
    edges=torch.as_tensor(b.EDGES,dtype=torch.float32,device='cuda')
    for actual,ref in zip([base.center,base.scale,base.offset],[center,scale,b.offset_for(rows['train0'],edges)]):
        torch.testing.assert_close(actual,ref)
    with np.load(src/f'predictions/Times9/run{i}/plan.npz') as f:
        np.testing.assert_array_equal(rows['plan']['id'],f['id'])
        np.testing.assert_allclose(curves(base,rows['plan']),f['S'],rtol=0,atol=1e-6)
    params=Window(net).params
    initial=b.dual.b.digest(params)
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01)
    torch.manual_seed(i+10000)
    np.random.seed(i+10000)
    random.seed(i+10000)
    orders=hashlib.sha256()
    net.train()
    logs=[]
    for step,(k,ix) in enumerate(schedule(rows,i)):
        orders.update(ix.cpu().numpy().tobytes())
        d=rows[k]
        x,m=d['dense']
        opt.zero_grad(set_to_none=True)
        _,z=b.dual.b.base.forward(net,'TimesNet',x[ix],m[ix],base.offset)
        task=b.dual.b.horizon_loss(z,d['t'][ix],d['e'][ix],edges).objective(regression_weight=weight)
        aux=penalty(z,levels[k][ix])
        loss=task+aux if arm=='TimesAux' else task
        logs.append(dict(seed=i,arm=arm,step=step,schedule=k,original=float(task.detach()),aux=float(aux.detach())))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
    assert len(logs)==64
    ref=json.loads((ROOT.parent/f'base_rate/runs/Center/run{i}/verified.json').read_text())
    assert ref['orders']==orders.hexdigest()
    final=b.dual.b.digest(params)
    assert initial!=final
    S,periods=b.ts.predict(net,rows['train0']['dense'],rows['plan']['dense'],base.offset)
    torch.save(dict(state=net.state_dict(),periods=periods,center=center,scale=scale,offset=base.offset),dest/'net.pt')
    obj=torch.load(dest/'net.pt',map_location='cpu',weights_only=True)
    base=predict10.Model('Times9',i).base
    base.net.load_state_dict(obj['state'])
    base.freq=obj['periods']
    assert b.dual.b.digest(Window(base.net).params)==final
    for k in KEYS:
        pred=curves(base,rows[k])
        if k=='plan':
            err=float(abs(S-pred).max())
            assert err<1e-6
        np.savez(dest/(k+'.npz'),S=pred,id=rows[k]['id'],age=rows[k]['age'])
    pd.DataFrame(logs).to_csv(dest/'terms.csv',index=False)
    marker.write_text(json.dumps(dict(seed=i,arm=arm,sha=sha,weight=weight,initial=initial,final=final,
        source=digest(origin/'model.pt'),steps=len(logs),orders=orders.hexdigest(),replay=err),indent=2))
    print('Verified',i,arm,err,flush=True)


if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    data=b.prepare()
    levels=targets26(data[0])
    for i in SEEDS:
        for arm in ['TimesPlain','TimesAux']:train(*data,levels,i,arm)
