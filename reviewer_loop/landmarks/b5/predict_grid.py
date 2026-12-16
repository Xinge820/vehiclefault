"""Predict from the selected B5 model. Inputs are preprocessed, chronological B2 prefixes."""
import argparse
from rotate_center import folder,ROOTS,record,checkpoint,load,b,torch,np
from check_roles import predict
from score_grid import a

class Forecaster:
    def __init__(self,arm,seed,net=None):
        if arm not in ROOTS:
            raise ValueError('Unknown training variant')
        path=folder(arm,seed)
        meta=record(path)
        ck=checkpoint(path)
        if (ck['width']!=202 or ck['seed']!=seed or meta['seed']!=seed or
            meta['epoch']!=ck['epoch'] or ck['edges']!=list(range(12,121,12))
            or meta['replay_max']>1e-6):
            raise ValueError('Incompatible or unverified checkpoint')
        self.net=load(net if net is not None else b.model(202,10),ck)
        self.seed=seed
        self.offset=ck['offset'].cuda()

    def __call__(self,x,valid):
        if (x.ndim!=3 or x.shape[1:]!=(32,202) or len(x)<1 or valid.dtype!=np.bool_
                or valid.shape!=x.shape[:2] or np.min(valid.sum(1))<4
                or not np.isfinite(x[valid]).all()):
            raise ValueError('Expected B2 features [N,32,202] and bool validity [N,32] with at least four observations')
        S,r=predict(self.net,'Base',self.offset,np.ascontiguousarray(x,dtype=np.float32),
                    np.ascontiguousarray(valid),self.seed)
        return dict(S=S,risk120=1.-S[:,-1],rmst120=a.restricted_mean(S),route=r)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=tuple(ROOTS),required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('prefixes',help='npz with x and valid, using the B2 training preprocessor')
    p.add_argument('output',help='new local .npz path')
    args=p.parse_args()
    with np.load(args.prefixes,allow_pickle=False) as data:
        out=Forecaster(args.arm,args.seed)(data['x'],data['valid'])
    with open(args.output,'xb') as f:
        np.savez_compressed(f,**out)
