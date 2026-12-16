"""CPU checks for padding, position, attention implementation and training summaries."""
import unittest
from types import MethodType,SimpleNamespace
import torch
from fit8 import encode,attend,summary
from start8 import initialize
from src.modules.rformerEncoder import RFormerEncoder


class ClockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.enc=RFormerEncoder(8,32,4,2,4).eval()

    def test_attend_matches_pytorch_without_decay(self):
        layer=self.enc.dynamic_tf.layers[0]
        h=torch.randn(3,8,32,requires_grad=True)
        mask=torch.arange(8)<torch.tensor([[0],[2],[6]])
        bias=torch.zeros(3,4,1,8).masked_fill(mask[:,None,None,:],-torch.inf)
        y=attend(layer,h,bias)
        ref=layer(h,src_key_padding_mask=mask)
        torch.testing.assert_close(y,ref,atol=2e-6,rtol=1e-5)
        dy=torch.randn_like(h)
        torch.testing.assert_close(torch.autograd.grad(y,h,dy)[0],torch.autograd.grad(ref,h,dy)[0])

    def test_attention_uses_different_lags(self):
        layer=self.enc.dynamic_tf.layers[0]
        h=torch.randn(2,8,32)
        bias=torch.zeros(2,4,1,8)
        y=attend(layer,h,bias)
        bias[0,1:,:,:-1]=-6.
        v=attend(layer,h,bias)
        torch.testing.assert_close(y[1],v[1])
        self.assertGreater((v[0]-y[0]).abs().max().item(),.01)

    def test_recency(self):
        x=torch.tensor([[-99.,-99.,5.,8.],[2.,3.,4.,5.],[-99.]*4]).view(1,3,1,4)
        dense,z=summary(x)
        torch.testing.assert_close(z.flatten(),torch.tensor([7.,64/15,0.]))
        x[0,1]=x[0,1].flip(-1)
        v=summary(x)[1]
        self.assertGreater(z[0,1].item(),v[0,1].item())
        torch.testing.assert_close(z[0,0],v[0,0])
        self.assertEqual(dense[0,2].abs().sum(),0)

    def test_identical_start_allows_distinct_gradients(self):
        head=torch.nn.Linear(32,10)
        net=SimpleNamespace(rformer=self.enc,head_hazard=head)
        raw=torch.rand(3,8,8,4)
        valid=torch.arange(8)[None,:]>=torch.tensor([0,2,7])[:,None]
        raw[~valid]=-99.
        initial=head.weight.norm(dim=1).mean().item()
        initialize(net,dict(patch=(raw,valid)),torch.zeros(8),torch.ones(8))
        torch.testing.assert_close(head.weight,head.weight[:1].expand_as(head.weight))
        torch.testing.assert_close(head.weight.norm(dim=1),torch.full((10,),initial))
        self.assertEqual(head.bias.abs().sum().item(),0.)
        h=head(torch.ones(1,32))
        (h*torch.arange(10)).sum().backward()
        self.assertGreater(head.weight.grad[-1].norm(),head.weight.grad[0].norm())
        scaled=raw.clone()
        scaled[:,:,2:]=raw[:,:,2:].clamp_min(0).sqrt()
        scaled[~valid]=-99.
        local=summary(scaled)[1]
        z=self.enc.state_encoder[0](local)
        w=valid.float()/valid.sum(1,keepdim=True)
        torch.testing.assert_close((w[:,:,None]*z).sum(1).mean(0),torch.zeros(32),atol=1e-6,rtol=0)

    def test_padding_and_batch(self):
        enc=self.enc
        enc.center8=torch.zeros(8)
        enc.scale8=torch.ones(8)
        enc.forward=MethodType(encode,enc)
        x=torch.rand(3,8,8,4)
        x[:,:,0,:]=torch.log1p(torch.arange(32).reshape(8,4))
        m=torch.arange(32).reshape(8,4)<torch.tensor([0,17,28])[:,None,None]
        x=x.masked_fill(m[:,:,None,:],-99.)
        pad=m.all(-1)
        y=enc(x,pad)[0]
        self.assertTrue(torch.isfinite(y).all())
        x[:,:,1:,:].masked_fill_(m[:,:,None,:],1e4)
        for j in range(3):
            v=enc(x[j:j+1],pad[j:j+1])[0]
            torch.testing.assert_close(y[j],v[0],rtol=1e-5,atol=2e-6)


if __name__=='__main__':
    unittest.main()
