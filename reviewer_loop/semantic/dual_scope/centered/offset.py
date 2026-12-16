"""Match train-only marginal restricted means via the existing 10 hazard offsets."""
from fit import HERE,OLD,DATA,SEEDS,b,torch,np,json,hashlib,previous
from train_roles import setup
from scania import canonicalize
from scipy.optimize import brentq
import pandas as pd
import sys

ARMS=('Base','G','L','Init','Center')
def src(arm,seed):
    if arm=='Center':
        return HERE/'Center'/'fits'/'H120'/f'run{seed}'
    return previous(arm,seed)

def aligned(arm,seed):
    return HERE/'offsets'/arm/'fits'/'H120'/f'run{seed}'

def load(net,ck):
    missing,unexpected=net.load_state_dict(ck['state'],strict=False)
    assert not unexpected and all(k.startswith('sem_encoder.backbone.') for k in missing)
    return net.eval()

@torch.no_grad()
def logits(net,arm,seed,rows,valid):
    assert valid.dtype==np.bool_
    scores,route,teacher=[],[],[]
    with setup(net,arm if arm in ('G','L') else 'Base',seed):
        for i in range(0,len(rows),b.base.BATCH):
            sl=slice(i,i+b.base.BATCH)
            x,m=canonicalize(torch.as_tensor(rows[sl],device='cuda'),torch.as_tensor(valid[sl],device='cuda'))
            out,z=b.base.forward(net,'V2',x,m,torch.zeros(10,device='cuda'))
            scores.append(z.cpu())
            route.append(out['top1'].cpu())
            teacher.append(out['teacher_target'].cpu())
    return torch.cat(scores),torch.cat(route).numpy(),torch.cat(teacher).numpy()

def survival(z,offset):
    return torch.nn.functional.logsigmoid(-(z+offset).double()).cumsum(1).exp().numpy()

def time(S):
    return 6.*(1+2*S[:,:-1].sum(1)+S[:,-1])

def estimate(z,offset,target):
    # Solve in double, then verify the offset as it is actually stored in float32.
    def gap(v):
        return time(survival(z.double(),offset.double()+v)).mean()-target
    return float(brentq(gap,-20,20))

def run():
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    d=np.load(DATA)
    assert set(d['train_id']).isdisjoint(d['val_id'])
    net=b.model(202,10)
    stats=[]
    for seed in SEEDS:
        for arm in ARMS:
            root=src(arm,seed)
            meta=json.loads((root/'verified.json').read_text())
            assert meta['data_sha256']==sha and meta['seed']==seed
            ck=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
            assert ck['epoch']==meta['epoch'] and ck['edges']==list(range(12,121,12))
            load(net,ck)
            offset=ck['offset']
            z,_,_=logits(net,arm,seed,d['train_x'],d['train_valid'])
            before=time(survival(z,offset)).mean()
            if arm=='Base':target=before
            shift=estimate(z,offset,target) if arm!='Base' else 0.
            adjusted=offset+shift
            after=time(survival(z,adjusted)).mean()
            assert abs(after-target)<1e-5
            # Freeze the scalar before loading validation features.
            out=aligned(arm,seed)
            out.mkdir(parents=True,exist_ok=True)
            # A separate optimizer may reuse training logits without an extra GPU pass.
            np.save(out/'train_logits.npy',z.numpy())
            info=dict(arm=arm,seed=seed,train_mean=float(before),target=float(target),
                      shift=shift,matched=float(after),epoch=ck['epoch'],data_sha256=sha)
            (out/'train.json').write_text(json.dumps(info,indent=2))
            torch.save(dict(ck,offset=adjusted),out/'model.pt')
            val,r,t=logits(net,arm,seed,d['val_x'],d['val_valid'])
            np.save(out/'validation_logits.npy',val.numpy())
            prior=np.load(root/'val.npz')
            orig=survival(val,offset)
            np.testing.assert_array_equal(prior['id'],d['val_id'])
            np.testing.assert_array_equal(prior['teacher'],t)
            np.testing.assert_array_equal(prior['router'],r)
            np.testing.assert_allclose(prior['S'],orig,atol=1e-6,rtol=1e-6)
            S=survival(val,adjusted)
            np.savez(out/'val.npz',**{**dict(prior),'S':S})
            print('ALIGNED',arm,seed,before,shift,after,flush=True)
            stats.append(dict(info,original_replay=float(abs(prior['S']-orig).max())))
    # Use an independently instantiated BGE and the unmodified model's offset path.
    del net
    torch.cuda.empty_cache()
    from check_roles import predict
    net=b.model(202,10)
    for info in stats:
        arm,seed=info['arm'],info['seed']
        root=aligned(arm,seed)
        ck=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
        load(net,ck)
        S,r=predict(net,arm if arm in ('G','L') else 'Base',ck['offset'].cuda(),d['val_x'],d['val_valid'],seed)
        val=np.load(root/'val.npz')
        np.testing.assert_array_equal(r,val['router'])
        np.testing.assert_allclose(S,val['S'],atol=1e-6,rtol=1e-6)
        info.update(replay_max=float(abs(S-val['S']).max()),route_mismatch=0)
        (root/'verified.json').write_text(json.dumps(info,indent=2))
        print('VERIFIED',arm,seed,info['replay_max'],flush=True)
    pd.DataFrame(stats).to_csv(HERE/'replay.csv',index=False)

if __name__=='__main__':run()
