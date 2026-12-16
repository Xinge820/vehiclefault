"""Label-free replay and fixed-weight sensitivity of the two stream inputs."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

from fit10 import HERE, SEEDS, TRIAL, CONTROLS, b, source
import coord
import predict7
import predict8

MODES = {'original':(False,False,False),'global':(True,True,False),
         'local':(False,False,True),'joint':(True,True,True)}


class Model:
    def __init__(self,arm,seed):
        if arm not in CONTROLS+(TRIAL,):
            raise ValueError(arm)
        self.arm = arm
        self.load(seed)

    def load(self,seed):
        if seed not in SEEDS:
            raise ValueError(seed)
        root = source(self.arm,seed)
        if self.arm=='Times9':
            with patch.multiple(predict7,HERE=root,TIMES=self.arm):
                self.base = predict7.Model(self.arm,seed)
        else:
            with patch.multiple(predict8,HERE=root,NAMES=[self.arm]):
                if hasattr(self,'base'):
                    self.base.load(seed)
                else:
                    self.base = predict8.Model(self.arm,seed)
            self.mode = 'joint' if self.arm==TRIAL else 'original'

    def __call__(self,x,extra,valid,mode=None):
        if self.arm=='Times9':
            if mode is not None:
                raise ValueError('Only the dual model supports branch interventions')
            with patch.object(predict7,'TIMES','Times9'):
                return self.base(x,extra,valid)
        prior,gg,lg = MODES[self.mode if mode is None else mode]
        coord.install(self.base.net.rformer,False,prior,gg,lg)
        return self.base(x,extra,valid)


def check(arms):
    from score10 import cohorts
    data = cohorts()
    inputs = {}
    for key,d in data.items():
        raw = b.block(key,True)
        with np.load(b.BASE/(key+'.npz')) as f:
            for field in ('age','id'):
                np.testing.assert_array_equal(raw[field],f[field])
            inputs[key] = raw['x'],f['x'],raw['valid']
    for arm in arms:
        rows,tests = [],[]
        model = Model(arm,SEEDS[0])
        for seed in SEEDS:
            if seed!=SEEDS[0]:
                model.load(seed)
            for key,d in data.items():
                path = source(arm,seed)/'predictions'/arm/f'run{seed}'/(key+'.npz')
                result = model(*inputs[key])
                with np.load(path) as p:
                    for field in ('age','id'):
                        np.testing.assert_array_equal(p[field],d[field])
                    S = p['S']
                    np.testing.assert_allclose(result['S'],S,rtol=0,atol=1e-6)
                    if arm!='Times9':
                        np.testing.assert_array_equal(result['route'],p['router'])
                mu = b.a.restricted_mean(S)
                np.testing.assert_allclose(mu,result['rmst120'],atol=1.2e-4,rtol=0)
                rows.append(dict(arm=arm,seed=seed,schedule=key,n=len(S),
                                 curve_max=np.max(np.abs(result['S']-S)),
                                 rmst_max=np.max(np.abs(result['rmst120']-mu))))
                if arm=='Times9':
                    continue
                short = d['bands']['short']
                partial = d['n'][short]%4!=0
                parts = tuple(z[short] for z in inputs[key])
                intact = model(*parts)
                for mode in MODES:
                    out = intact if mode==model.mode else model(*parts,mode=mode)
                    SS = out['S']
                    np.testing.assert_allclose(SS[~partial],intact['S'][~partial],atol=1e-6,rtol=0)
                    dest = HERE/'interventions'/arm/f'run{seed}'/key
                    dest.mkdir(exist_ok=True,parents=True)
                    np.savez(dest/(mode+'.npz'),id=d['id'][short],age=d['age'][short],S=SS)
                    v = out['rmst120']
                    ibs = b.a.trapezoid(d['wc'][short]*SS**2+d['ws'][short]*(1-SS)**2,b.EDGES,axis=1)/108
                    hit = d['hits'][short]
                    u,e = d['u'][short],d['event'][short]
                    tests.append(dict(arm=arm,seed=seed,schedule=key,mode=mode,n=len(v),
                                      partial=int(partial.sum()),C_mean120=b.a.simple(-v,u,e),
                                      C120=b.a.simple(out['risk120'],u,e),IBS=ibs.mean(),
                                      event_RMSE=np.sqrt(np.mean((v[hit]-u[hit])**2)),
                                      changed=int((out['route']!=intact['route']).sum()),
                                      rmst_change=np.abs(v-intact['rmst120']).mean(),
                                      batch_delta=np.max(np.abs(intact['S']-S[short]))))
            print('Replayed',arm,seed,rows[-1]['curve_max'],flush=True)
        dest = HERE/'replay'
        dest.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(dest/(arm+'.csv'),index=False)
        if tests:
            pd.DataFrame(tests).to_csv(dest/(arm+'_modes.csv'),index=False)
        del model
        torch.cuda.empty_cache()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--model',choices=CONTROLS+(TRIAL,))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    if args.check:
        check([args.model] if args.model else CONTROLS+(TRIAL,))
    elif args.model and args.seed is not None and args.input and args.output:
        with np.load(args.input) as f:
            result = Model(args.model,args.seed)(f['x'],f['extra'],f['valid'])
        with args.output.open('xb') as target:
            np.savez(target,**result)
    else:
        p.error('Supply --check or --model, --seed, --input and --output')
