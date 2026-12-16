"""One B10-compatible training candidate, paired with the original six checkpoints."""
import argparse
import torch
from context12 import HERE,B10,fit10,SEEDS,b,patch
from views12 import mode12

ARM='Smooth'
MODE='global'


def verify(seed):
    ref=b.dual.record(B10/'models/Coord'/f'run{seed}')
    cur=b.dual.record(HERE/'models'/ARM/f'run{seed}')
    assert cur['arm']==ARM and ref['arm']=='Coord'
    for field in ('seed','initial','init','sha','params','regression_weight'):
        assert ref[field]==cur[field],field
    n=min(len(cur['orders']),len(ref['orders']))
    assert n>=6 and ref['orders'][:n]==cur['orders'][:n]
    assert cur['replay_max']<=1e-6 and cur['best']==max(cur['history'])
    assert cur['epoch']==1+cur['history'].index(cur['best'])
    return dict(seed=seed,arm=ARM,epoch=cur['epoch'],epochs=len(cur['history']),plan_C120=cur['best'],
                common_orders=n,params=cur['params'],initial=cur['initial'],max_delta=cur['replay_max'])


def run(seeds):
    data=b.prepare()
    for seed in seeds:
        # fit10.fit only queries the archived Dual9/42 training reference during fitting.
        assert fit10.source('Dual9',42)==fit10.OLD
        with patch.multiple(fit10,HERE=HERE,TRIAL=ARM),mode12(MODE):
            fit10.fit(ARM,seed,*data)
        print('Matched B10',seed,verify(seed)['common_orders'],flush=True)
        torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',choices=SEEDS,type=int,default=SEEDS)
    run(p.parse_args().seeds)
