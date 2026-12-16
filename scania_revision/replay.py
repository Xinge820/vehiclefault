"""Reload selected checkpoints, verify development predictions and test padding invariance."""
import argparse
from pathlib import Path
from train import torch,np,HERE,PILOT,cohort,model_for,forward,validation_periods,BATCH
from scania import canonicalize

@torch.no_grad()
def replay(name,folder):
    data=np.load(PILOT/'development.npz')
    pred=np.load(folder/(name+'.npz'))
    saved=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
    assert saved['epoch']==int(pred['epoch'])
    net=model_for(name,data['train_x'].shape[-1])
    missing,extra=net.load_state_dict(saved['state'],strict=False)
    assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
    net.cuda().eval()
    x,m,*_=cohort(data,'val',name)
    tr=cohort(data,'train',name) if name=='TimesNet' else None
    if name=='V2':
        values=torch.tensor(data['val_x'],device=x.device)
        n=torch.tensor(data['val_timing'][:,0],device=x.device)
        valid=torch.arange(values.size(1),device=x.device)[None,:]<n[:,None]
        # Vary width and pad values, then let the public preprocessing function handle alternate masks.
        values[~valid]=12345.
        values=torch.cat([torch.ones_like(values[:,:9]),values],dim=1)
        valid=torch.cat([torch.zeros_like(valid[:,:9]),valid],dim=1)
        alt,mask=canonicalize(values,valid)
        assert torch.equal(alt,x) and torch.equal(mask,m)
        x,m=alt,mask
    scores=[]
    routes=[]
    with validation_periods(net,tr,name) as periods:
        assert len(periods)==len(saved['periods'])
        for p,q in zip(periods,saved['periods']):
            assert torch.equal(p,q)
        offset=saved['offset'].cuda()
        for a,b in zip(x.split(BATCH),m.split(BATCH)):
            out,logits=forward(net,name,a,b,offset)
            scores.append(torch.nn.functional.logsigmoid(-logits.double()).cumsum(1).exp().cpu())
            if name=='V2':
                assert (out['pool_weights'][b==0]==0).all()
            if 'top1' in out: routes.append(out['top1'].cpu())
    S=torch.cat(scores).numpy()
    print(name,'epoch',saved['epoch'],'vehicles',len(S),'maximum survival discrepancy',np.abs(S-pred['S']).max())
    np.testing.assert_allclose(S,pred['S'],rtol=1e-4,atol=1e-5)
    if routes:
        np.testing.assert_array_equal(torch.cat(routes).numpy(),pred['router'])
        print(name,'routing matches checkpoint predictions')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'run42')
    p.add_argument('models',nargs='+')
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=True
    for name in args.models:
        replay(name,args.out)
        torch.cuda.empty_cache()

