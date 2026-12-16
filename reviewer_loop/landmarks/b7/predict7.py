"""B7 inference from chronological B2 and B3 measurements. No labels required."""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import numpy as np
import torch
from data7 import BASE, HERE, KEYS, SEEDS, old
from fit7 import D, SGS, TIMES, numeric, attach, ts, dual
from train_survival import MODELS, curves, summary
from scania import canonicalize

NAMES = [SGS,TIMES,*MODELS]


def channels(x,extra,valid):
    if (x.ndim!=3 or x.shape[1:]!=(32,202) or not len(x)
            or extra.shape!=(len(x),32,72) or valid.shape!=x.shape[:2] or valid.dtype!=np.bool_
            or valid.sum(1).min()<4 or not np.array_equal(valid,np.arange(32)<valid.sum(1)[:,None])
            or not np.isfinite(x[valid]).all() or not np.isfinite(extra[valid]).all()
            or np.min(x[...,0][valid])<0):
        raise ValueError('Need B2 x, B3 extra, and boolean valid. Chronological valid rows come first.')
    raw = np.concatenate([x[:,:,:-16],extra,x[:,:,-16:]],axis=-1).astype('f')
    raw[~valid] = 0.
    return torch.tensor(raw,device='cuda'),torch.tensor(valid,device='cuda')


class Model:
    def __init__(self,arm,seed):
        self.arm = arm
        root = HERE/'models'/arm/f'run{seed}'
        record = dual.record(root)
        ck = dual.checkpoint(root)
        if (ck['seed']!=seed or ck['epoch']!=record['epoch'] or ck['sha']!=record['sha']
                or record['replay_max']>1e-6):
            raise ValueError('Missing or invalid replay')
        self.offset = ck['offset'].cuda()
        if arm in (SGS,TIMES):
            assert ck['arm']==arm
            self.center,self.scale = ck['center'].cuda(),ck['scale'].cuda()
            if arm==SGS:
                self.net = dual.b.model(D,10)
                attach(self.net,self.center,self.scale)
                dual.load(self.net,ck)
            else:
                self.net = ts.model(D)
                self.net.load_state_dict(ck['state'])
                self.freq = ck['periods']
        else:
            assert ck['model']==arm
            self.net = MODELS[arm](ck['width']).cuda()
            self.net.load_state_dict(ck['state'])
            self.mu,self.sd = [v.cuda() for v in ck['scalers']['x' if arm=='Dynamic-DeepHit' else 's']]
        self.net.eval()

    def timesnet(self,x,m):
        from models import TimesNet
        pos = 0
        def fixed(h,k):
            nonlocal pos
            idx = torch.tensor(self.freq[pos%len(self.freq)])
            pos += 1
            assert idx.numel()==k
            return (h.shape[1]//idx).numpy(),torch.fft.rfft(h,dim=1).abs().mean(-1)[:,idx.to(h.device)]
        z = []
        with patch.object(TimesNet,'FFT_for_Period',fixed):
            for v,b in zip(x.split(128),m.split(128)):
                z.append(ts.rot.base.forward(self.net,TIMES,v,b.long(),self.offset)[1])
        return torch.nn.functional.logsigmoid(-torch.cat(z).double()).cumsum(1).exp().cpu().numpy()

    @torch.no_grad()
    def __call__(self,x,extra,valid):
        # Importing the B2 trainer enables TF32. Native survival fits ran
        # in a separate process with the default FP32 matmul setting.
        saved = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = self.arm in (SGS,TIMES)
            return self._forecast(x,extra,valid)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved

    def _forecast(self,x,extra,valid):
        raw,m = channels(x,extra,valid)
        out = {}
        if self.arm==SGS:
            S,r,_ = dual.b.evaluate(self.net,canonicalize(raw,m),self.offset)
            out['route'] = r
        elif self.arm==TIMES:
            S = self.timesnet(numeric(raw,m,self.center,self.scale),m)
        else:
            dynamic = self.arm=='Dynamic-DeepHit'
            if dynamic:
                d = dict(x=((raw-self.mu)/self.sd).clamp(-5,5).masked_fill(~m[:,:,None],0),m=m)
            else:
                s = torch.cat([summary(v,b) for v,b in zip(raw.split(512),m.split(512))])
                d = dict(s=((s-self.mu)/self.sd).clamp(-5,5),m=m)
            S = curves(self.net,d,self.offset,self.arm=='DeepSurv',dynamic)
        out.update(S=S,risk120=1-S[:,-1],rmst120=6*(1+2*S[:,:-1].sum(1)+S[:,-1]))
        return out


def check(arms):
    with np.load(old.DATA) as f, np.load(BASE/'plan.npz') as g:
        np.testing.assert_array_equal(f['val_id'],g['id'])
        inputs = (f['val_x'],g['x'],f['val_valid'])
    for arm in arms:
        for seed in SEEDS:
            instance = Model(arm,seed)
            out = instance(*inputs)
            with np.load(HERE/'predictions'/arm/f'run{seed}/plan.npz') as ref:
                diff = abs(ref['S']-out['S']).max()
                np.testing.assert_allclose(ref['S'],out['S'],atol=1e-6,rtol=1e-6)
                if arm==SGS:
                    np.testing.assert_array_equal(ref['router'],out['route'])
                print('Verified unlabeled',arm,seed,diff,flush=True)
            del instance
            torch.cuda.empty_cache()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--model',choices=NAMES)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    if args.check:
        check([args.model] if args.model else NAMES)
    elif args.model and args.seed is not None and args.input and args.output:
        with np.load(args.input) as f:
            out = Model(args.model,args.seed)(f['x'],f['extra'],f['valid'])
        with args.output.open('xb') as dest:
            np.savez(dest,**out)
    else:
        p.error('Supply --check or --model, --seed, --input and --output')
