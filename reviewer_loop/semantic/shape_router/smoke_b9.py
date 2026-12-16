"""Optional CPU smoke test with a local Dual9 checkpoint and frozen BGE-M3."""
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'reviewer_loop/landmarks/b9'))
import fit9
import scania
from .adapter import install, forward


def run(root):
    torch.manual_seed(42)
    scania.ROOT = root
    path = root / 'reviewer_loop/landmarks/b9/models/Dual9/run42/model.pt'
    ck = torch.load(path, weights_only=True, map_location='cpu')
    net = scania.make_model('V2', fit9.b.D)
    fit9.start8.clock.install(net, 'Start', ck['center'], ck['scale'])
    missing, extra = net.load_state_dict(ck['state'], strict=False)
    assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
    raw = torch.rand(3, 32, fit9.b.D)
    raw[:, :, 0] = torch.log1p(torch.arange(1., 33.))
    x, mask = scania.canonicalize(raw, torch.arange(32) < torch.tensor([4, 12, 32])[:, None])
    net.eval()
    with torch.no_grad():
        baseline = net(x, padding_mask=mask)
        assert baseline['hazard_logits'].isfinite().all()
        assert not any(k.startswith('shape_query.') for k in net.state_dict())
    install(net, mode='parts')
    context = torch.randn(3, 10)
    target = torch.arange(3)
    offset = ck['offset']
    with torch.no_grad():
        a, z = forward(net, x, mask, offset, context)
        b, z2 = forward(net, x, mask, offset, context, target.roll(1))
        torch.testing.assert_close(z, z2, atol=0, rtol=0)
        assert torch.equal(a['top1'], b['top1'])
        assert torch.equal(a['top1'], a['expert_probs'].argmax(-1))
        assert z.shape == (3, 10) and torch.isfinite(z).all()
        state = {k: v.clone() for k, v in net.state_dict().items()
                 if not k.startswith('sem_encoder.backbone.')}
        net.shape_query.weight.zero_()
        missing, extra = net.load_state_dict(state, strict=False)
        assert not extra and all(k.startswith('sem_encoder.backbone.') for k in missing)
        torch.testing.assert_close(z, forward(net, x, mask, offset, context)[1], atol=0, rtol=0)
    net.train()
    net.sem_encoder.backbone.eval()
    out, logits = forward(net, x, mask, offset, context, target)
    assert torch.equal(out['teacher_target'], target)
    out['loss_route'].backward()
    grad = net.shape_query.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(p.grad is None for p in net.sem_encoder.backbone.parameters())
    print('OK: Dual9 baseline, Top-1, target independence, reload, gradient and frozen BGE')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets-root', type=Path, default=ROOT)
    run(parser.parse_args().assets_root)
