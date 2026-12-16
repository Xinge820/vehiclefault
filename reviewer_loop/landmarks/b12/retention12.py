"""Repeat the training-car omission diagnostic once both encoders have been fitted."""
import torch
import pandas as pd
from context12 import HERE,SEEDS,b
from fit12 import ARM,MODE
from views12 import mode12
from mask12 import inputs,encoder,canonicalize,branch,drop_middle,summary


@torch.no_grad()
def run():
    x,m=inputs('train0')
    mask=(m.sum(1)>12)&(m.sum(1)<=24)
    x,m=x[mask],m[mask]
    rows=[]
    for seed in SEEDS:
        net=encoder(seed)
        for arm,mode in [('Coord','base'),(ARM,MODE)]:
            if arm==ARM:
                ck=b.dual.checkpoint(HERE/'models'/arm/f'run{seed}')
                for k in ['center','scale']:
                    torch.testing.assert_close(getattr(net,k+'8'),ck[k],rtol=0,atol=0)
                state={k.removeprefix('rformer.'):v for k,v in ck['state'].items() if k.startswith('rformer.')}
                state.update(center8=ck['center'],scale8=ck['scale'])
                net.load_state_dict(state,strict=True)
            old,new=[],[]
            with mode12(mode):
                for a,v in zip(x.split(128),m.split(128)):
                    old.append(branch(net,*canonicalize(a,v)))
                    new.append(branch(net,*canonicalize(a,drop_middle(v))))
            g,l=torch.cat(old,1)
            h,r=torch.cat(new,1)
            for name,u,v in [('G',g,h),('L',l,r),('sum',g+l,h+r)]:
                scale,change,relative=summary(u,v)
                rows.append(dict(seed=seed,arm=arm,branch=name,n=len(u),
                                 scale=scale,change=change,relative=relative))
        print('Omission',seed,flush=True)
    table=pd.DataFrame(rows)
    out=HERE/'reports'
    out.mkdir(exist_ok=True)
    table.to_csv(out/'retention.csv',index=False)
    print(table.groupby(['arm','branch']).relative.mean())


if __name__=='__main__':
    run()
