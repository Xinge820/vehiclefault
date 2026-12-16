"""Measure whether a one-readout omission changes training-car representations."""
import torch
import pandas as pd
from context12 import HERE,FIRST
from views12 import MODES,mode12
from balance11 import encoder,drop_middle
from inspect10 import branch,canonicalize,inputs


def summary(a,c):
    before=a.double()
    delta=before-c
    rms=lambda x:x.square().mean().sqrt().item()
    scale=rms(before-before.mean(0))
    return scale,rms(delta),rms(delta)/scale


@torch.no_grad()
def run():
    x,m=inputs('train0')
    select=(m.sum(1)>12)&(m.sum(1)<=24)
    x,m=x[select],m[select]
    rows=[]
    for i in FIRST:
        net=encoder(i)
        for mode in MODES:
            old,new=[],[]
            with mode12(mode):
                for a,v in zip(x.split(128),m.split(128)):
                    old.append(branch(net,*canonicalize(a,v)))
                    new.append(branch(net,*canonicalize(a,drop_middle(v))))
            g,l=torch.cat(old,1)
            h,r=torch.cat(new,1)
            for name,a,c in [('G',g,h),('L',l,r),('sum',g+l,h+r)]:
                scale,change,relative=summary(a,c)
                rows.append(dict(seed=i,mode=mode,branch=name,n=len(a),scale=scale,
                                 change=change,relative=relative))
            print(i,mode,rows[-1]['relative'],flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'mask.csv',index=False)
    print(df.groupby(['mode','branch'])[['scale','change','relative']].mean())


if __name__=='__main__':
    run()
