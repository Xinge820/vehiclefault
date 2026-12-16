"""Center the Local last affine at initialization using only the training prefixes."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'roles'
sys.path.insert(0,str(OLD))
import init_roles as ir
from train_roles import DATA,SEEDS,b,torch,np,patch,json,hashlib
from analyze_roles import folder as previous

def folder(arm,seed):
    if arm in ('Init','Center'):
        return HERE/'Center'/'fits'/'H120'/f'run{seed}'
    return previous(arm,seed)

@torch.no_grad()
def moments(enc,x,valid):
    mode=enc.training
    enc.eval()
    captured=[]
    hook=enc.fusion_layer.register_forward_pre_hook(lambda module,args:captured.append(args))
    try:
        stats=[]
        for rows,m in zip(x.split(128),valid.bool().split(128)):
            enc(rows,src_key_padding_mask=~m)
            g,l=captured.pop()
            assert m.any(1).all()
            z=torch.stack([g,l]).double()
            w=m.double()/m.sum(1,keepdim=True)
            stats.append(torch.stack([(z*w[None,:,:,None]).sum((1,2)),(z.square()*w[None,:,:,None]).sum((1,2))]))
        mean,second=torch.stack(stats).sum(0)/len(x)
        return mean,(second-mean.square()).mean(-1).sqrt()
    finally:
        enc.train(mode)
        hook.remove()

@torch.no_grad()
def center(enc,x,valid):
    # Keep native B2 precision for training. Compute this single initialization in FP32.
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        mean,dev=moments(enc,x,valid)
        factor=float(dev[0]/dev[1])
        lin=enc.state_encoder[-1]
        lin.weight.mul_(factor)
        lin.bias.mul_(factor).add_(mean[1].float(),alpha=1-factor)
        after,s=moments(enc,x,valid)
        torch.testing.assert_close(after,mean,rtol=1e-5,atol=2e-6)
        torch.testing.assert_close(s,dev[0].repeat(2),rtol=1e-5,atol=1e-6)
        return dict(factor=factor,G_init=float(dev[0]),L_init=float(dev[1]),L_rescaled=float(s[1]),
                    max_mean_shift=float((after-mean).abs().max()),n_valid=int(valid.sum()))
    finally:
        torch.backends.cuda.matmul.allow_tf32=tf32

def run():
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    # ir.fit uses 'Init' as its internal name. Route it to a fresh local folder.
    class Target:
        def __truediv__(self,key):
            assert key=='Init'
            return HERE/'Center'
    with np.load(DATA) as d:
        assert set(d['train_id']).isdisjoint(d['val_id'])
        tr=b.base.cohort(d,'train','V2')
        va=b.base.cohort(d,'val','V2')
        for seed in SEEDS:
            print('CENTER',seed,flush=True)
            with patch.object(ir,'HERE',Target()),patch.object(ir,'match',center),patch.object(ir,'folder',folder):
                ir.fit(seed,d,tr,va,sha)
            torch.cuda.empty_cache()
if __name__=='__main__':run()
