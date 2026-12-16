"""Pure B12 prediction from B2+B3 measurements. Optional fixed-weight crossovers."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from context12 import HERE,B10,KEYS,SEEDS,b,patch
from fit12 import ARM,MODE
from views12 import mode12
import predict10 as p

SWITCH={'Coord':'B10On',ARM:'B12Off'}


class Model:
    def __init__(self,seed,arm=ARM):
        if arm not in SWITCH:
            raise ValueError(arm)
        self.arm=arm
        self.root=HERE if arm==ARM else B10
        self.load(seed)

    def load(self,seed):
        with patch.multiple(p,TRIAL=self.arm,source=lambda name,i:self.root):
            if hasattr(self,'model'):
                self.model.load(seed)
            else:
                self.model=p.Model(self.arm,seed)

    def __call__(self,x,extra,valid,switch=False):
        use=(self.arm==ARM)!=switch
        with mode12(MODE if use else 'base'):
            return self.model(x,extra,valid)


def check():
    data={}
    for key in KEYS:
        d=b.block(key,True)
        with np.load(b.BASE/(key+'.npz')) as f:
            for field in ('id','age'):
                np.testing.assert_array_equal(d[field],f[field])
            data[key]=(d['x'],f['x'],d['valid']),d['id'],d['age']
    rows=[]
    for arm,name in SWITCH.items():
        model=Model(SEEDS[0],arm)
        for seed in SEEDS:
            if seed!=SEEDS[0]:
                model.load(seed)
            for k,(inputs,ids,ages) in data.items():
                ref=model.root/'predictions'/arm/f'run{seed}'/(k+'.npz')
                base=model(*inputs)
                with np.load(ref) as old:
                    np.testing.assert_array_equal(old['id'],ids)
                    np.testing.assert_array_equal(old['age'],ages)
                    np.testing.assert_array_equal(old['router'],base['route'])
                    curve=np.abs(old['S']-base['S']).max()
                    rmst=np.abs(b.a.restricted_mean(old['S'])-base['rmst120']).max()
                    assert curve<=1e-6 and rmst<=1.2e-4
                    teacher=old['teacher']
                switched=model(*inputs,switch=True)
                dest=HERE/'predictions'/name/f'run{seed}'
                dest.mkdir(parents=True,exist_ok=True)
                path=dest/(k+'.npz')
                if path.exists():
                    with np.load(path) as f:
                        np.testing.assert_allclose(f['S'],switched['S'],atol=1e-6,rtol=0)
                        np.testing.assert_array_equal(f['router'],switched['route'])
                else:
                    np.savez(path,S=switched['S'],id=ids,age=ages,teacher=teacher,router=switched['route'])
                n=inputs[-1].sum(1)
                for band,mask in [('all',n>=4),('middle',(n>=13)&(n<=24))]:
                    change=switched['rmst120'][mask]-base['rmst120'][mask]
                    route=switched['route'][mask]!=base['route'][mask]
                    rows.append(dict(arm=arm,seed=seed,schedule=k,band=band,n=len(change),
                                     curve_max=curve,rmst_max=rmst,switch=name,
                                     changed=int(route.sum()),rmst_MAD=np.abs(change).mean()))
            print('Replayed',arm,seed,flush=True)
        del model
    out=HERE/'fixed'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'replay.csv',index=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--seed',choices=SEEDS,type=int)
    cli.add_argument('--input',type=Path)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.check:
        check()
    elif args.input and args.output and args.seed is not None:
        with np.load(args.input) as f:
            pred=Model(args.seed)(f['x'],f['extra'],f['valid'])
        with args.output.open('xb') as f:
            np.savez(f,**pred)
    else:
        cli.error('Supply --check or --seed, --input and --output')
