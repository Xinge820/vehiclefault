"""Label-free B13 inference with the B18 state. Default action is six-seed replay."""
from fit18 import ROOT,MAIN,ARMS,OUT,SEEDS,np,pd,Path
import predict16
from unittest.mock import patch
import argparse
from reverse18 import EXTRA
from strata18 import NAMES2
from fold18 import MORE

ARMS=ARMS+EXTRA+NAMES2+MORE


class Model(predict16.Model):
    def __init__(self,seed,arm=MAIN):
        if arm not in ARMS:raise ValueError(arm)
        super().__init__(seed,arm)

    def load(self,seed):
        with patch.object(predict16,'HERE',ROOT):super().load(seed)


def check(arm):
    dest=OUT if arm==MAIN else OUT/arm
    with patch.multiple(predict16.predict14,HERE=ROOT,OUT=dest,CANDIDATE=arm,Model=lambda seed:Model(seed,arm)):
        predict16.predict14.check()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=ARMS,default=MAIN)
    p.add_argument('--seed',choices=SEEDS,type=int,default=42)
    for k in ('input','readouts','output'):p.add_argument('--'+k,type=Path)
    args=p.parse_args()
    if not any((args.input,args.readouts,args.output)):check(args.arm)
    elif args.input and args.readouts and args.output:
        model=Model(args.seed,args.arm)
        with np.load(args.input) as f:
            pred=model(*(f[k] for k in ['x','extra','valid','id','age']),
                       pd.read_csv(args.readouts,usecols=predict16.predict14.COLS))
        with args.output.open('xb') as stream:np.savez(stream,**pred)
    else:p.error('Supply all three paths or none for replay')
