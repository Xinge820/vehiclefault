"""Quick shape, gradient and inference independence checks, CPU only."""
from neural import build, validation_periods, torch, HERE, np, LENGTH
d=np.load(HERE/'development.npz')
torch.manual_seed(42)
for name in ['LSTM','TimesNet']:
    x=torch.tensor(d['train_x'][:64])
    mask=(torch.arange(LENGTH)[None,:]<torch.tensor(d['train_timing'][:64,:1])).long()
    model=build(name,x.shape[2])
    out=model(x[:32],padding_mask=mask[:32])['hazard_logits']
    assert torch.isfinite(out).all() and out.shape==(32,10)
    out.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad(), validation_periods(model,(x,mask),name):
        a=model(x[:1],padding_mask=mask[:1])['hazard_logits']
        b=model(x[:16],padding_mask=mask[:16])['hazard_logits'][:1]
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    print(name,'passed')

