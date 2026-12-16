"""Synthetic tests for affine centering and training-only head optimization."""
from fit import center,moments,torch,np
from src.modules.rformerEncoder import RFormerEncoder
from offset import estimate,survival,time
from refine import minimize_train

torch.set_num_threads(2)
torch.manual_seed(5)
net=RFormerEncoder(12,32,4,2,4,dropout=0.).eval()
x=torch.randn(150,8,12,4)+.5
valid=torch.rand(150,8)>.3
valid[:,-1]=True
x[~valid]=-99
def capture():
    pair=[]
    hook=net.fusion_layer.register_forward_pre_hook(lambda m,args:pair.append(args))
    with torch.no_grad():net(x,src_key_padding_mask=~valid)
    hook.remove()
    return pair[0]
before=capture()
mu,_=moments(net,x,valid)
keys={k:v.clone() for k,v in net.state_dict().items()}
info=center(net,x,valid)
after=capture()
torch.testing.assert_close(before[0],after[0],atol=0,rtol=0)
torch.testing.assert_close(after[1].double(),(before[1].double()-mu[1])*info['factor']+mu[1],atol=1e-5,rtol=1e-5)
assert {k for k,v in net.state_dict().items() if not torch.equal(v,keys[k])}=={'state_encoder.2.weight','state_encoder.2.bias'}
assert not net.training
assert info['max_mean_shift']<2e-6
print('PASS Local affine, unchanged Global, weighted mean, masking, eval mode')
z=torch.randn(400,10)
initial=torch.full((10,),-5.)
t=108.
shift=estimate(z,initial,t)
off=initial+shift
assert abs(time(survival(z,off)).mean()-t)<1e-5
y=torch.rand(400)*200+.1
e=torch.rand(400)<.1
f,report=minimize_train(z.double(),off,t,y,e)
assert report['after_loss']<report['before_loss']
assert abs(time(survival(z,f)).mean()-t)<1e-5
assert (np.diff(survival(z,f),axis=1)<=0).all()
print('PASS mean constraint, same objective decreases, valid curves',report)
