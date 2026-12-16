"""Paired B3 rotation with mean-preserving Local initialization, no extra layers."""
from pathlib import Path
import sys, hashlib, json, argparse
from unittest.mock import patch
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
B3=HERE.parent/'b3'
DUAL=HERE.parents[1]/'semantic/dual_scope'
sys.path[:0]=[str(B3),str(DUAL/'confirmation')]
import fit_rotate as rot
from train_centered import inputs,checkpoint,record,center,load,survival,time,estimate,b
from check_roles import predict

SEEDS=(42,1,2)
ROOTS={'B2':HERE.parent/'b2','B3':B3/'rotate','Local':HERE/'Local','Combined':HERE/'Combined'}
ROOTS.update(PhaseLocal=HERE/'PhaseLocal',Phase=HERE/'Phase')

def folder(name,seed):
    return ROOTS[name]/'fits/H120'/f'run{seed}'

def cohorts():
    d,sha=rot.load_data(False)
    train=b.base.cohort(d,'train','V2')
    val=b.base.cohort(d,'val','V2')
    digest=hashlib.sha256(bytes.fromhex(sha))
    def item(tr,x):
        assert set(x['train_id']).isdisjoint(d['val_id'])
        assert len(np.unique(x['train_id']))==len(x['train_id'])
        return tr,torch.as_tensor(x['train_event'],device='cuda',dtype=torch.bool)
    calendars=[item(train,d)]
    for j in range(1,4):
        f=B3/'calendar'/f'fold{j}.npz'
        digest.update(f.read_bytes())
        with np.load(f) as x:
            calendars.append(item(b.base.cohort(x,'train','V2'),x))
    return d,train,val,calendars,digest.hexdigest()

def fit_one(seed,d,tr,va,cal,sha,phased=False):
    ref=folder('B3',seed)
    base=record(ref)
    assert base['data_sha256']==sha and base['seed']==seed
    arm,final=('PhaseLocal','Phase') if phased else ('Local','Combined')
    dest=folder(arm,seed)
    schedule_hash=sha
    if phased:
        schedule_hash=hashlib.sha256(bytes.fromhex(sha)+(HERE/'phase.py').read_bytes()).hexdigest()
    holder={}
    def factory(width,k,train=None):
        if train is None:
            return holder['net']
        net=b.model(width,k,train)
        holder['net']=net
        def digest():return b.digest([p for p in net.parameters() if p.requires_grad])
        assert digest()==base['initial']
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            info=center(net.rformer,train,tr[1])
        info.update(before=base['initial'],after=digest())
        (dest/'init.json').write_text(json.dumps(info,indent=2))
        print('CENTER',seed,info['factor'],flush=True)
        return net
    with patch.object(rot,'HERE',ROOTS[arm]),patch.object(rot,'model',factory):
        rot.run(d,tr,va,'H120',seed,tr[0].shape[2],schedule_hash,cal)
    local=record(dest)
    info=json.loads((dest/'init.json').read_text())
    assert local['initial']==info['after'] and base['initial']==info['before']
    n=min(len(local['orders']),len(base['orders']))
    assert n>=6
    if phased:
        assert record(folder('Local',seed))['initial']==local['initial']
        assert local['training_n']==[len(cal[i%4][1]) for i in range(len(local['orders']))]
        assert sum(local['training_n'][:4])==sum(base['training_n'][:4])
    else:
        assert local['orders'][:n]==base['orders'][:n]
        assert local['training_n'][:n]==base['training_n'][:n]
    assert local['replay_max']<1e-6 and local['epoch']==np.argmax(local['history'])+1
    out=folder(final,seed)
    if (out/'verified.json').exists():
        assert record(out)['data_sha256']==schedule_hash
        return
    net=holder.get('net') or b.model(202,10)
    for path in (ref,dest):
        ck=checkpoint(path)
        load(net,ck)
        z=inputs(net,tr)
        avg=float(time(survival(z,ck['offset'])).mean())
        if path==ref: target=avg
    delta=estimate(z,ck['offset'],target)
    new=ck['offset']+delta
    result=float(time(survival(z,new)).mean())
    assert abs(result-target)<1e-5
    out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,offset=new),out/'model.pt')
    meta=dict(seed=seed,epoch=ck['epoch'],data_sha256=schedule_hash,target=target,before=avg,
              after=result,shift=delta,shared_epochs=n)
    (out/'train.json').write_text(json.dumps(meta,indent=2))
    S,r,t=b.evaluate(net,va,new.cuda())
    for path in (ref,dest):
        with np.load(path/'val.npz') as original:
            for field,values in [('id',d['val_id']),('age',d['val_age']),('teacher',t)]:
                np.testing.assert_array_equal(original[field],values)
            if path==dest:np.testing.assert_array_equal(original['router'],r)
    np.savez(out/'val.npz',S=S,router=r,teacher=t,id=d['val_id'],age=d['val_age'],
             edges=ck['edges'],epoch=ck['epoch'])
    saved=checkpoint(out)
    load(net,saved)
    sr,rr=predict(net,'Base',saved['offset'].cuda(),d['val_x'],d['val_valid'],seed)
    np.testing.assert_array_equal(r,rr)
    np.testing.assert_allclose(S,sr,atol=1e-6,rtol=1e-6)
    meta.update(replay_max=float(abs(S-sr).max()),route_mismatch=0)
    (out/'verified.json').write_text(json.dumps(meta,indent=2))
    print('VERIFIED',final,meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=p.parse_args()
    data,tr,va,cal,sha=cohorts()
    for seed in args.seeds:
        fit_one(seed,data,tr,va,cal,sha)
        torch.cuda.empty_cache()
