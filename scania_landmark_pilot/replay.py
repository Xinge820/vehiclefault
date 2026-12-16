"""Verify saved epochs against validation predictions and tabulate routing by real sequence length."""
from neural import HERE, build, tensors, BATCH, validation_periods, torch, np
import sys

@torch.no_grad()
def replay(name):
    data=np.load(HERE/'development.npz')
    saved=torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)
    pred=np.load(HERE/(name+'.npz'))
    assert saved['epoch']==int(pred['epoch'])
    net=build(name,data['val_x'].shape[-1])
    missing,extra=net.load_state_dict(saved['state'],strict=False)
    assert all(k.startswith('sem_encoder.backbone.') for k in missing) and not extra
    net.cuda().eval()
    x,m,*_=tensors(data,'val',name)
    tr=tensors(data,'train',name) if name=='TimesNet' else None
    proposed=name=='Proposed'
    rates=[]
    decisions=[]
    with validation_periods(net,tr,name) as periods:
        for p,q in zip(periods,saved.get('periods',[])):
            assert torch.equal(p,q)
        for a,b in zip(x.split(BATCH),m.split(BATCH)):
            with torch.autocast('cuda',enabled=proposed,dtype=torch.bfloat16):
                out=net(a,padding_mask=b,**({'raw_x':a} if proposed else {}))
                rates.append((out['hazard_logits'].float()+saved['offset'].cuda()).exp().cpu())
            if proposed:
                decisions.append(out['top1'].cpu())
    S=np.exp(-torch.cat(rates).numpy().astype(float).cumsum(axis=1))
    err=np.max(np.abs(S-pred['S']))
    print(name,'epoch',saved['epoch'],'maximum survival difference',err)
    np.testing.assert_allclose(S,pred['S'],rtol=1e-4,atol=1e-5)
    if proposed:
        route=torch.cat(decisions).numpy()
        pad=data['val_timing'][:,0]<32
        print('padded',np.bincount(route[pad],minlength=3),'full',np.bincount(route[~pad],minlength=3))
        np.savez(HERE/'routes.npz',id=data['val_id'],route=route,padded=pad)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    for name in sys.argv[1:]:
        replay(name)

