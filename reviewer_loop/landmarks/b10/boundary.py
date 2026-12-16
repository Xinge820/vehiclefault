"""Fixed B9 encoder diagnostics with the same short histories and weights."""
import pandas as pd
import torch
from inspect10 import encoder,inputs,branch,canonicalize,FIRST,HERE
import coord

MODES = {'original':(False,False,False,False),'fill':(True,False,False,False),
         'global':(True,True,True,False),'local':(False,False,False,True),
         'key_only':(False,True,False,False),'gains':(False,False,True,True),
         'masked':(False,True,True,True),'joint':(True,True,True,True)}


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    x,m = inputs('train0')
    keep = (m.sum(1)>4)&(m.sum(1)<=12)
    x,m = x[keep],m[keep]
    nm = m.clone()
    nm[:,0] = False
    before = canonicalize(x,m)
    after = canonicalize(x,nm)
    rows = []
    for seed in FIRST:
        enc = encoder(seed)
        for mode,flags in MODES.items():
            coord.install(enc,*flags)
            def read(data):
                return torch.cat([branch(enc,r,v) for r,v in zip(*(a.split(128) for a in data))],1)
            delta = read(before)-read(after)
            for drop in (False,True):
                take = ((m.sum(1)%4)==1)==drop
                g,l = delta[:,take]
                rms = lambda a: float(a.square().mean().sqrt())
                rows.append(dict(seed=seed,mode=mode,drop_patch=drop,n=int(take.sum()),
                                 delta_g=rms(g),delta_l=rms(l),delta_sum=rms(g+l)))
    df = pd.DataFrame(rows)
    ref = pd.read_csv(HERE/'sensitivity.csv').query('band=="short"')
    idx = ['seed','drop_patch']
    cols = ['delta_g','delta_l','delta_sum']
    import numpy as np
    np.testing.assert_allclose(df[df['mode']=='original'].set_index(idx).sort_index()[cols],
                               ref.set_index(idx).sort_index()[cols],atol=1.e-5,rtol=0)
    df.to_csv(HERE/'boundary.csv',index=False)
    print(df.groupby(['mode','drop_patch'])[cols].mean().round(5))


if __name__=='__main__':
    run()
