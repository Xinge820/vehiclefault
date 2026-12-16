"""Unit checks for branch, content-mask and evaluation behavior."""
import torch
from train_roles import setup,drop_content
from src.modules.rformerEncoder import RFormerEncoder

def run():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    net=torch.nn.Module()
    enc=net.rformer=RFormerEncoder(12,32,4,2,4,dropout=0.)
    valid=torch.tensor([[1]*8,[0]*7+[1],[0]*5+[1]*3]).bool()
    # Protect the sole readout and reject modifications on padding.
    masks=valid.repeat(1000,1)
    sample=torch.ones((*masks.shape,3))
    values=drop_content(sample,masks,torch.Generator().manual_seed(43))
    assert values[~masks].eq(1).all()
    hidden=values.eq(0).all(-1)
    assert not (hidden==masks).all(-1).any()
    assert .12<hidden[::3].float().mean()<.18
    x=torch.randn(3,8,12,4)
    x[~valid]=-99.
    def call(z): return enc(z,src_key_padding_mask=~valid)
    net.eval()
    full=call(x)
    with setup(net,'Mask',42):
        torch.testing.assert_close(call(x),full,rtol=0,atol=0)
        net.train()
        called=[]
        hook=enc.patch_norm.register_forward_hook(lambda m,args,y:called.append(y))
        for _ in range(8): call(x)
        hook.remove()
        assert torch.stack(called)[:,valid].eq(0).all(-1).any()
    for arm,on,off in [('G',enc.dynamic_tf,enc.state_encoder),('L',enc.state_encoder,enc.dynamic_tf)]:
        net.zero_grad(set_to_none=True)
        with setup(net,arm,42):
            y,_=call(x)
            y[valid].square().mean().backward()
            assert all(p.grad is None for p in off.parameters())
            assert any(p.grad is not None and p.grad.norm()>0 for p in on.parameters())
        net.eval()
        torch.testing.assert_close(call(x),full,rtol=0,atol=0)
    # Reorder within a patch without changing its mean, or alter an entirely different patch.
    for arm in ('G','L'):
        with setup(net,arm,42):
            start=call(x)[0]
            rev=call(x.flip(-1))[0]
            alt=x.clone()
            alt[0,0]+=3.
            other=call(alt)[0]
            if arm=='L':
                torch.testing.assert_close(start,rev,atol=1e-6,rtol=1e-5)
                torch.testing.assert_close(start[0,-1],other[0,-1],rtol=0,atol=0)
            else:
                assert not torch.allclose(start,rev)
                assert not torch.allclose(start[0,-1],other[0,-1])
    print('PASS isolation and gradients, restored modules, masked support, exact evaluation, patch permutation and context')
if __name__=='__main__':run()
