"""Cache only the inputs to frozen survival heads, locally. No label enters inference."""
import sys
import json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
B5 = HERE.parent / 'b5'
sys.path.insert(0, str(B5))
import timesnet_b3 as ts
import rotate_center as dual

ARMS = ('TimesNet', 'Combined', 'B3')
KEYS = ('plan','shift1','shift2','shift3')


@torch.no_grad()
def collect(arm, net):
    nt = arm == 'TimesNet'
    if nt:
        d, cal, sha = ts.datasets()
        train = cal[0][0]
    else:
        d, train, _, cal, sha = dual.cohorts()
    blocks = {'train'+str(j):v[0] for j,v in enumerate(cal)}
    ids = {'train0': d['train_id']}
    for j in range(1,4):
        with np.load(HERE.parent / 'b3/calendar' / f'fold{j}.npz') as f:
            ids[f'train{j}'] = f['train_id']
    for key in KEYS:
        if key == 'plan':
            data = d
        else:
            with np.load(HERE.parent / 'b4' / (key+'.npz')) as f:
                data = dict(f)
        ids[key] = data['val_id']
        blocks[key] = ts.cohort(data,'val') if nt else dual.b.base.cohort(data,'val','V2')
    for seed in ts.SEEDS:
        root = B5 / arm / f'run{seed}' if nt else dual.folder(arm,seed)
        dest = HERE/'cache'/arm/f'run{seed}'
        dest.mkdir(parents=True,exist_ok=True)
        meta = dual.record(root)
        assert meta['data_sha256'] == sha and meta['seed'] == seed
        ck = dual.checkpoint(root)
        assert ck['epoch'] == meta['epoch']
        if nt:
            net.load_state_dict(ck['state'])
            layer = net.backbone.projection
        else:
            dual.load(net,ck)
            layer = net.head_hazard
        net.eval()
        errors = {}
        for key, block in blocks.items():
            captured = []
            hook = layer.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach().float().cpu()))
            try:
                if nt:
                    S,p = ts.predict(net,train,block,ck['offset'].cuda())
                    assert p == ck['periods']
                    # The first training-only pass estimates FFT frequencies.
                    assert len(captured.pop(0)) == 512
                else:
                    S,r,t = dual.b.evaluate(net,block,ck['offset'].cuda())
            finally:
                hook.remove()
            x = torch.cat(captured).numpy()
            assert len(x) == len(S) and np.isfinite(x).all()
            if key in KEYS:
                with np.load(B5/'predictions'/arm/dest.name/(key+'.npz')) as f:
                    np.testing.assert_array_equal(f['id'],ids[key])
                    np.testing.assert_allclose(f['S'],S,rtol=1e-6,atol=1e-6)
                    if not nt:
                        np.testing.assert_array_equal(f['router'],r)
                    errors[key] = float(abs(f['S']-S).max())
            np.savez(dest/(key+'.npz'),x=x,S=S,id=ids[key])
        (dest/'verified.json').write_text(json.dumps(dict(seed=seed,epoch=meta['epoch'],errors=errors,sha=sha)))
        print('Verified',arm,seed,errors,flush=True)


if __name__ == '__main__':
    collect('TimesNet',ts.model(202))
    torch.cuda.empty_cache()
    model = dual.b.model(202,10)
    for arm in ARMS[1:]:
        collect(arm,model)
        torch.cuda.empty_cache()
