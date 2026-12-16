"""One-off train-only scale matching by changing the last Local linear initialization."""
from train_roles import HERE,B2,b,SEEDS,DATA,ORIGINAL,patch,hashlib,json,torch,np
from analyze_roles import folder
from check_roles import predict
import pandas as pd

@torch.no_grad()
def amplitudes(enc,x,valid):
    mode=enc.training
    enc.eval()
    captured=[]
    hook=enc.fusion_layer.register_forward_pre_hook(lambda module,args:captured.append(args))
    try:
        blocks=[]
        for rows,m in zip(x.split(128),valid.bool().split(128)):
            enc(rows,src_key_padding_mask=~m)
            g,l=captured.pop()
            assert m.any(1).all()
            blocks.append(torch.stack([((z.float().square().mean(2)*m).sum(1)/m.sum(1)) for z in (g,l)],1))
        return torch.cat(blocks).double().mean(0).sqrt().cpu()
    finally:
        enc.train(mode)
        hook.remove()

@torch.no_grad()
def match(enc,x,valid):
    before=amplitudes(enc,x,valid)
    assert (before>0).all()
    factor=float(before[0]/before[1])
    enc.state_encoder[-1].weight.mul_(factor)
    enc.state_encoder[-1].bias.mul_(factor)
    after=amplitudes(enc,x,valid)
    # The B2 runner enables TF32. Allow for rounding after rescaling a matrix.
    torch.testing.assert_close(after,before[0].repeat(2),rtol=5e-5,atol=1e-6)
    return dict(factor=factor,G_init=float(before[0]),L_init=float(before[1]),L_rescaled=float(after[1]))

def fit(seed,d,tr,va,sha):
    root=HERE/'Init'
    dest=folder('Init',seed)
    ref=folder('Base',seed)
    refmeta=json.loads((ref/'verified.json').read_text())
    assert sha==refmeta['data_sha256']
    scales=root/f'init{seed}.json'
    def custom(width,k,train=None):
        net=ORIGINAL(width,k,train)
        if train is not None:
            def digest(): return b.digest([p for p in net.parameters() if p.requires_grad])
            initial=digest()
            assert initial==refmeta['initial']
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                report=match(net.rformer,train,tr[1])
            report.update(seed=seed,initial=initial,adjusted=digest(),ntrain=len(train))
            print('INIT',seed,report,flush=True)
            scales.write_text(json.dumps(report,indent=2))
        return net
    with patch.object(b,'model',custom),patch.object(b,'HERE',root):
        b.run(d,tr,va,'H120',seed,202,sha)
    meta=json.loads((dest/'verified.json').read_text())
    assert meta['initial']==json.loads(scales.read_text())['adjusted']!=refmeta['initial']
    n=min(len(meta['orders']),len(refmeta['orders']))
    assert n>=6 and meta['orders'][:n]==refmeta['orders'][:n]
    with np.load(dest/'val.npz') as new,np.load(ref/'val.npz') as old:
        for key in ('teacher','age','id','edges'):
            np.testing.assert_array_equal(new[key],old[key])
    print('PAIRED Init',seed,n,meta['replay_max'],flush=True)

def replay(d):
    net=ORIGINAL(202,10)
    rows=[]
    for seed in SEEDS:
        path=folder('Init',seed)
        ck=torch.load(path/'model.pt',map_location='cpu',weights_only=True)
        missing,unexpected=net.load_state_dict(ck['state'],strict=False)
        assert not unexpected and all(k.startswith('sem_encoder.backbone.') for k in missing)
        s,r=predict(net,'Base',ck['offset'].cuda(),d['val_x'],d['val_valid'],seed)
        with np.load(path/'val.npz') as p:
            np.testing.assert_array_equal(r,p['router'])
            np.testing.assert_allclose(s,p['S'],rtol=1e-4,atol=1e-5)
            rows.append(dict(arm='Init',seed=seed,max_survival_diff=abs(p['S']-s).max(),route_mismatches=0))
    out=HERE/'reports'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'init_replay.csv',index=False)
    print(rows)

if __name__=='__main__':
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    with np.load(DATA) as d:
        assert set(d['train_id']).isdisjoint(d['val_id'])
        tr=b.base.cohort(d,'train','V2')
        va=b.base.cohort(d,'val','V2')
        for seed in SEEDS:
            fit(seed,d,tr,va,sha)
            torch.cuda.empty_cache()
        replay(d)
