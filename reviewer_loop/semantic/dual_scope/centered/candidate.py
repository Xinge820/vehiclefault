"""Opt-in B2 dual-stream inference. No changes to the default model or data pipeline."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
B2=HERE.parents[2]/'landmarks/b2'
sys.path.insert(0,str(B2))
import train_b2 as b
from scania import canonicalize

def checkpoint(seed,version):
    if seed not in (42,1,2): raise ValueError('Expected seed 42, 1 or 2')
    dest={'center':HERE/'Center','common':HERE/'offsets/Center','interval':HERE/'refined/Center'}[version]
    return dest/'fits/H120'/f'run{seed}'

class DualStream:
    """Load one seed at a time. Inputs must follow the B2 preprocessor and clock."""
    def __init__(self,seed,version='common',model=None):
        root=checkpoint(seed,version)
        meta=json.loads((root/'verified.json').read_text())
        ck=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
        if (meta['seed']!=seed or ck['seed']!=seed or ck['epoch']!=meta['epoch']
                or ck['width']!=202 or ck['age_schedule']!='B2'
                or ck['edges']!=list(range(12,121,12)) or meta['replay_max']>1e-6):
            raise ValueError('Wrong or unverified checkpoint')
        self.model=b.model(202,10) if model is None else model
        missing,extra=self.model.load_state_dict(ck['state'],strict=False)
        if extra or any(not k.startswith('sem_encoder.backbone.') for k in missing):
            raise RuntimeError('Model state mismatch')
        self.model.eval()
        self.offset=ck['offset'].cuda()
        self.edges=np.array(ck['edges'])

    @torch.no_grad()
    def predict(self,rows,valid):
        if (rows.ndim!=3 or rows.shape[1:]!=(32,202) or valid.shape!=rows.shape[:2]
                or valid.dtype!=np.bool_ or not len(rows)):
            raise ValueError('Expected B2 rows [B,32,202] and bool mask [B,32]')
        outputs,routes=[],[]
        for i in range(0,len(rows),b.base.BATCH):
            batch=slice(i,i+b.base.BATCH)
            x,m=canonicalize(torch.as_tensor(rows[batch],device='cuda',dtype=torch.float32),
                              torch.as_tensor(valid[batch],device='cuda'))
            y,z=b.base.forward(self.model,'V2',x,m,self.offset)
            outputs.append(torch.nn.functional.logsigmoid(-z.double()).cumsum(1).exp().cpu())
            routes.append(y['top1'].cpu())
        s=torch.cat(outputs).numpy()
        return dict(S=s,risk120=1-s[:,-1],rmst120=6*(1+2*s[:,:-1].sum(1)+s[:,-1]),
                    route=torch.cat(routes).numpy(),edges=self.edges.copy())

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--versions',nargs='+',choices=['center','common','interval'],default=['common'])
    args=cli.parse_args()
    with np.load(B2/'data/development.npz') as d:
        x,m=d['val_x'],d['val_valid']
        net=b.model(202,10)
        for version in args.versions:
            for seed in (42,1,2):
                path=checkpoint(seed,version)
                bundle=DualStream(seed,version,net)
                out=bundle.predict(x,m)
                with np.load(path/'val.npz') as ref:
                    np.testing.assert_array_equal(ref['id'],d['val_id'])
                    np.testing.assert_array_equal(ref['router'],out['route'])
                    np.testing.assert_allclose(ref['S'],out['S'],atol=1e-6,rtol=1e-6)
                    np.testing.assert_array_equal(ref['edges'],out['edges'])
                    print('PASS',version,seed,len(x),'max difference',abs(ref['S']-out['S']).max(),flush=True)
