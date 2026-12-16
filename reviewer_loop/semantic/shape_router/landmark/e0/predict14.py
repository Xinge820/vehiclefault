"""Replay B14 as a single original B13 model, without calibration modules or trees."""
import argparse
from cache14 import HERE,BASE,Model as Original,KEYS,SEEDS,np,torch,b,digest,source,OUT
from predict13 import read_prefixes,pd,Path,COLS
from final14 import ARMS,CANDIDATE


class Model(Original):
    def __init__(self,seed,arm=CANDIDATE):
        self.variant=arm
        super().__init__('Parts',seed)

    @torch.no_grad()
    def load(self,seed):
        super().load(seed)
        path=HERE/'models'/self.variant/f'run{seed}/adapter.pt'
        ck=torch.load(path,weights_only=True,map_location='cpu')
        assert ck['arm']==self.variant and ck['source']==digest(source(seed)) and ck['seed']==seed
        for name,t in [('B',self.net.moe.lora_b),('A',self.net.moe.lora_a)]:
            assert t.shape==ck[name].shape and torch.isfinite(ck[name]).all()
            t.copy_(ck[name])
        self.signature=digest(path)


def check():
    data={}
    for k in KEYS:
        d=b.block(k,True)
        with np.load(b.BASE/(k+'.npz')) as f:
            for j in ('id','age'):
                np.testing.assert_array_equal(f[j],d[j])
            data[k]=d['x'],f['x'],d['valid'],d['id'],d['age']
    table=[]
    raw=read_prefixes(pd.concat([pd.Series(v[4],index=v[3]) for v in data.values()],axis=1).max(axis=1))
    for i in SEEDS:
        if i==SEEDS[0]:
            model=Model(i)
        else:
            model.load(i)
        for k,values in data.items():
            pred=model(*values,raw,diagnostic=True)
            with np.load(HERE/'forced'/CANDIDATE/f'run{i}/{k}.npz') as ref:
                for j in ('id','age','forced'):
                    np.testing.assert_array_equal(pred[j],ref[j])
                route=ref['router']
                np.testing.assert_array_equal(route,pred['router'].ravel())
                z=ref['forced'][np.arange(len(route)),route].astype(float)
                S=np.exp(-np.logaddexp(0.,z).cumsum(1))
            with np.load(BASE/'forced/Parts'/f'run{i}/{k}.npz') as old:
                np.testing.assert_array_equal(old['router'].ravel(),route)
                np.testing.assert_array_equal(old['target'],pred['target'])
            err=abs(pred['S']-S).max()
            terr=abs(pred['rmst120']-b.a.restricted_mean(S)).max()
            assert err<1e-6 and terr<1.2e-4
            table.append(dict(seed=i,schedule=k,n=len(route),adapter=model.signature,
                              curve_max=err,rmst_max=terr,route_changes=0))
        print('Verified',i,flush=True)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(table).to_csv(OUT/'replay.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--arm',choices=ARMS,default=CANDIDATE)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=42)
    for key in ['input','readouts','output']:
        parser.add_argument('--'+key,type=Path)
    args=parser.parse_args()
    if args.check:
        check()
    elif args.input and args.readouts and args.output:
        model=Model(args.seed,args.arm)
        with np.load(args.input) as f:
            out=model(*(f[k] for k in ('x','extra','valid','id','age')),pd.read_csv(args.readouts,usecols=COLS))
        with args.output.open('xb') as stream:
            np.savez(stream,**out)
    else:
        parser.error('Use --check or supply --input, --readouts and --output.')
