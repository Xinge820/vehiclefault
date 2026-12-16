"""B15 label-free replay and single-checkpoint inference, using B13's input contract."""
import argparse
from unittest.mock import patch
from common15 import HERE,OUT,SEEDS,np,pd,Path
from final15 import MAIN,ARMS
import predict14


class Model(predict14.Model):
    def __init__(self,seed,arm=MAIN):
        super().__init__(seed,arm)

    def load(self,seed):
        with patch.object(predict14,'HERE',HERE):
            super().load(seed)


def check(arm=MAIN):
    # Reuse B14's raw-history assertions, including every forced expert and the B13 route.
    dest=OUT if arm==MAIN else OUT/arm
    with patch.multiple(predict14,HERE=HERE,OUT=dest,CANDIDATE=arm,Model=lambda seed: Model(seed,arm)):
        predict14.check()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--arm',choices=[*ARMS,'Switch','Clock','Roles','ReverseRoles','Both','Shuffle'],default=MAIN)
    p.add_argument('--seed',choices=SEEDS,type=int,default=42)
    for k in ('input','readouts','output'):p.add_argument('--'+k,type=Path)
    args=p.parse_args()
    if args.check:
        check(args.arm)
    elif args.input and args.readouts and args.output:
        model=Model(args.seed,args.arm)
        with np.load(args.input) as f:
            pred=model(*(f[k] for k in ['x','extra','valid','id','age']),
                       pd.read_csv(args.readouts,usecols=predict14.COLS))
        with args.output.open('xb') as stream:np.savez(stream,**pred)
    else:
        p.error('Use --check or supply --input, --readouts and --output')
