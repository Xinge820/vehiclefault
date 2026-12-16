"""Exercise real BGE-M3 on CPU, without consuming validation labels."""
from train import PILOT,torch,np,model_for
from scania import canonicalize,ScaniaFaultModel

def check():
    data=np.load(PILOT/'development.npz')
    length=data['train_timing'][:,0].astype(int)
    ids=[np.flatnonzero(length==i)[0] for i in [4,7,19,32,32]]
    x=torch.tensor(data['train_x'][ids])
    valid=torch.arange(32)[None,:]<torch.tensor(length[ids])[:,None]
    xp,mp=canonicalize(x,valid)
    net=model_for('V2',x.shape[-1],xp)
    net.eval()
    with torch.no_grad():
        base=ScaniaFaultModel.forward(net,xp[-2:],padding_mask=mp[-2:],raw_x=xp[-2:])
        corrected=net(xp[-2:],mp[-2:])
        for key in ['hazard_logits','expert_probs','alpha']:
            torch.testing.assert_close(base[key],corrected[key],rtol=1e-4,atol=1e-5)
        assert not any('flight' in s or 'Mach' in s for s in net.sem_encoder.concept_texts)
        a=net(xp,mp)
        assert not a['pool_weights'][mp==0].any()
        torch.testing.assert_close(a['pool_weights'].sum(1),torch.ones(len(x)))
        alt=x.clone()
        alt[~valid]=torch.randn_like(alt[~valid])*100
        b=net(*canonicalize(alt,valid))
        for key in ['hazard_logits','expert_probs','top1','teacher_target','pool_weights']:
            torch.testing.assert_close(a[key],b[key],rtol=0.,atol=0.)
        print('Unpadded forward matches shared model. Padded weights zero. Changed pad values leave all outputs identical.')
    net.train()
    net.sem_encoder.backbone.eval()
    out=net(xp,mp)
    out['loss_alpha'].backward(retain_graph=True)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.rformer.parameters())
    net.zero_grad(set_to_none=True)
    (out['hazard_logits'].square().mean()+out['loss_route']).backward()
    for prefix in ['rformer','sem_encoder.reprogrammer','sem_encoder.stats_proj','fusion_proj','moe.lora_b','head_hazard']:
        gradients=[p.grad for k,p in net.named_parameters() if k.startswith(prefix) and p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients) and any(g.abs().sum()>0 for g in gradients),prefix
    assert all(p.grad is None for p in net.sem_encoder.backbone.parameters())
    print('Alpha alignment and all trainable stages receive gradients. BGE-M3 remains frozen.')
if __name__=='__main__':
    torch.manual_seed(42)
    check()

