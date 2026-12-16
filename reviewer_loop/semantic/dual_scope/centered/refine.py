"""One train-only constrained refinement of the ten original B2 intercepts."""
from fit import HERE,DATA,SEEDS,b,torch,np,json,hashlib
from offset import ARMS,aligned,load,survival,time,pd
from scipy.optimize import minimize
from check_roles import predict
import argparse

def refined(arm,seed):
    return HERE/'refined'/arm/'fits'/'H120'/f'run{seed}'

def minimize_train(z,initial,target,duration,event):
    edges=torch.arange(12.,121.,12.,dtype=torch.float64)
    def evaluate(v):
        x=torch.tensor(v,dtype=torch.float64,requires_grad=True)
        parts=b.horizon_loss(z+x,duration,event,edges)
        loss=parts.objective()
        residual=parts.capped_time.mean()-target
        gl=torch.autograd.grad(loss,x,retain_graph=True)[0]
        gt=torch.autograd.grad(residual,x)[0]
        return float(loss.detach()),gl.numpy(),float(residual.detach()),gt.numpy()
    cache={}
    def step(v):
        key=v.tobytes()
        if key not in cache:
            cache.clear()
            cache[key]=evaluate(v)
        return cache[key]
    start=initial.double().numpy()
    before=step(start)[0]
    assert abs(step(start)[2])<1e-5
    sol=minimize(lambda v:step(v)[:2],start,method='SLSQP',jac=True,
        constraints=[dict(type='eq',fun=lambda v:step(v)[2],jac=lambda v:step(v)[3])],
        options={'ftol':1e-10,'maxiter':180})
    assert sol.success,sol.message
    final=torch.from_numpy(sol.x).float()
    after,_,error,_=evaluate(final.numpy())
    assert after<=before+1e-8 and abs(error)<1e-5
    return final,dict(before_loss=before,after_loss=after,mean_gap=error,steps=int(sol.nit))

def optimize(arm,seed,d):
    orig=aligned(arm,seed)
    path=refined(arm,seed)
    meta=json.loads((orig/'train.json').read_text())
    assert meta['data_sha256']==hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert meta['seed']==seed and meta['arm']==arm
    ck=torch.load(orig/'model.pt',map_location='cpu',weights_only=True)
    z=torch.from_numpy(np.load(orig/'train_logits.npy')).double()
    duration=torch.tensor(d['train_u'],dtype=torch.float32).double()
    event=torch.tensor(d['train_event'],dtype=torch.bool)
    off,diagnostic=minimize_train(z,ck['offset'],meta['target'],duration,event)
    path.mkdir(parents=True,exist_ok=True)
    meta.update(diagnostic,initial_offset=ck['offset'].tolist(),final_offset=off.tolist())
    (path/'train.json').write_text(json.dumps(meta,indent=2))
    torch.save(dict(ck,offset=off),path/'model.pt')
    print('FIT',arm,seed,diagnostic,flush=True)

def verify(arms,seeds,d):
    net=b.model(202,10)
    rows=[]
    for seed in seeds:
        for arm in arms:
            parent=aligned(arm,seed)
            path=refined(arm,seed)
            meta=json.loads((path/'train.json').read_text())
            orig=np.load(parent/'val.npz')
            ck=torch.load(path/'model.pt',map_location='cpu',weights_only=True)
            load(net,ck)
            val=torch.from_numpy(np.load(parent/'validation_logits.npy'))
            expected=survival(val,ck['offset'])
            S,r=predict(net,arm if arm in ('G','L') else 'Base',ck['offset'].cuda(),d['val_x'],d['val_valid'],seed)
            np.testing.assert_array_equal(r,orig['router'])
            np.testing.assert_allclose(S,expected,atol=1e-6,rtol=1e-6)
            np.savez(path/'val.npz',**{**dict(orig),'S':S})
            meta.update(replay_max=float(abs(S-expected).max()),route_mismatch=0)
            (path/'verified.json').write_text(json.dumps(meta,indent=2))
            rows.append(meta)
            print('VERIFIED',arm,seed,meta['replay_max'],flush=True)
    pd.DataFrame(rows).to_csv(HERE/'refine_replay.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fit',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args=p.parse_args()
    assert args.fit or args.verify
    with np.load(DATA) as d:
        if args.fit:
            for seed in args.seeds:
                for arm in args.arms:
                    optimize(arm,seed,d)
        if args.verify:verify(args.arms,args.seeds,d)
