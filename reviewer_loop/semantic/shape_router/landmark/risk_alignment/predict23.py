"""A single joint checkpoint, same raw history interface as B13."""
from base23 import *
from mod22 import attach,detach
from predict13 import Model as Parent,COLS
import argparse


class Joint(Parent):
    def __init__(self,arm,seed):
        if arm not in ARMS:raise ValueError(arm)
        self.variant=arm
        super().__init__('Parts',seed)

    def load(self,seed):
        if hasattr(self,'handle'):
            detach(self.net,self.handle)
            del self.handle
        super().load(seed)
        p=ROOT/'runs'/self.variant/f'run{seed}'
        ck=torch.load(p/'net.pt',weights_only=True,map_location='cpu')
        meta=json.loads((p/'verified.json').read_text())
        assert all(ck[k]==v for k,v in meta.items() if k!='replay')
        assert ck['source']==digest(source(seed)) and ck['seed']==seed and ck['arm']==self.variant
        if self.variant=='RankFiLM':
            self.handle=attach(self.net,ck['state']['modulation.mean'],'FiLM')
        missing=self.net.load_state_dict(ck['state'],strict=False)
        assert not missing.unexpected_keys and all(k.startswith('sem_encoder.backbone.') for k in missing.missing_keys)
        assert b.dual.b.digest(Window(self.net).params)==ck['final']
        torch.testing.assert_close(self.offset.cpu(),ck['offset'],atol=0,rtol=0)
        self.net.eval()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=ARMS,default='RankFiLM')
    p.add_argument('--seed',type=int,choices=SEEDS,default=42)
    for field in ['input','readouts','output']:p.add_argument('--'+field,type=Path,required=True)
    args=p.parse_args()
    model=Joint(args.arm,args.seed)
    with np.load(args.input) as x:
        pred=model(*(x[j] for j in ['x','extra','valid','id','age']),pd.read_csv(args.readouts,usecols=COLS))
    with args.output.open('xb') as f:np.savez(f,**pred)
