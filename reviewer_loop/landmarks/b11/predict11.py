"""Label-free B11 inference and fixed-checkpoint input sensitivity, one process per job."""
from pathlib import Path
from unittest.mock import patch
import argparse
import numpy as np
import pandas as pd
import torch

from fit11 import HERE, SEEDS, ARMS, NAMES, b, numeric, NUMERIC
import predict10 as p


def predict(model,inputs,gain=True):
    fn=numeric if gain else NUMERIC
    with patch.object(b,'numeric',fn),patch.object(p.predict7,'numeric',fn):
        return model(*inputs)


def load(arm,seed,model=None):
    with patch.object(p,'source',lambda a,s:HERE):
        if model is None:
            return p.Model(arm,seed)
        model.load(seed)
        return model


def check(arm):
    rows=[]
    model=None
    for seed in SEEDS:
        model=load(arm,seed,model)
        for key in b.KEYS:
            raw=b.block(key,True)
            with np.load(b.BASE/(key+'.npz')) as f:
                for field in ('id','age'):
                    np.testing.assert_array_equal(raw[field],f[field])
                inputs=raw['x'],f['x'],raw['valid']
            actual=predict(model,inputs)
            path=HERE/'predictions'/arm/f'run{seed}'/(key+'.npz')
            with np.load(path) as ref:
                for field in ('id','age'):
                    np.testing.assert_array_equal(raw[field],ref[field])
                S=ref['S']
                np.testing.assert_allclose(S,actual['S'],atol=1e-6,rtol=0)
                if arm=='Coord':
                    np.testing.assert_array_equal(actual['route'],ref['router'])
            mu=b.a.restricted_mean(S)
            np.testing.assert_allclose(mu,actual['rmst120'],atol=1.2e-4,rtol=0)
            removed=predict(model,inputs,False)
            row=dict(arm=NAMES[arm],seed=seed,schedule=key,n=len(mu),
                     curve_max=np.abs(actual['S']-S).max(),rmst_max=np.abs(actual['rmst120']-mu).max(),
                     removed_MAD=np.abs(removed['rmst120']-actual['rmst120']).mean())
            if arm=='Coord':
                row['changed_routes']=int((removed['route']!=actual['route']).sum())
            for name,out in [('C',actual),('removed_C',removed)]:
                for group,k in [('all',raw['valid'].sum(1)>0),('short',raw['valid'].sum(1)<=12)]:
                    row[name+'_'+group]=b.a.simple(-out['rmst120'][k],raw['u'][k],raw['event'][k])
            rows.append(row)
        print('Replay',arm,seed,max(r['curve_max'] for r in rows),flush=True)
    dest=HERE/'reports'
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/('replay_'+NAMES[arm]+'.csv'),index=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--model',choices=NAMES.values())
    cli.add_argument('--seed',choices=SEEDS,type=int)
    cli.add_argument('--input',type=Path)
    cli.add_argument('--output',type=Path)
    opt=cli.parse_args()
    arms=[a for a in ARMS if not opt.model or NAMES[a]==opt.model]
    if opt.check:
        for arm in arms:
            check(arm)
            torch.cuda.empty_cache()
    elif opt.model and opt.seed is not None and opt.input and opt.output:
        model=load(arms[0],opt.seed)
        with np.load(opt.input) as f:
            pred=predict(model,(f['x'],f['extra'],f['valid']))
        with opt.output.open('xb') as target:
            np.savez(target,**pred)
    else:
        cli.error('Use --check or --model, --seed, --input, --output')
