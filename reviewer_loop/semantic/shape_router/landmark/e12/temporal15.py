"""Use a common logit level and a group-dependent temporal profile."""
from fit15 import *


def profiles(tr):
    v,fold=aux(tr)
    with np.load(HERE/'horizons.npz') as f:
        np.testing.assert_array_equal(fold,f['fold'])
        np.testing.assert_array_equal(tr['ids'],f['id'])
        target=f['z']
    # Only deviations from each vehicle's average risk inform the timing contrasts.
    x,r=tr['x'],tr['r']
    A,_,scale=common(tr,v.mean(1),pen=4096)
    old=x@(tr['w']+A)+tr['bias']
    timing=target-old
    timing-=timing.mean(1,keepdims=True)
    shared=ridge(x,timing,4096)
    resid=timing-x@shared
    profile=A+.5*shared
    locals=[]
    for j in range(3):
        mask=r==j
        locals.append(ridge(x[mask],resid[mask],512))
    local=np.stack(locals)
    separate=np.stack([ridge(x[r==j],timing[r==j],4096) for j in range(3)])
    return dict(TimeGroup=profile+.5*local,TimeShared=np.stack([profile]*3),
                TimeSplit=A+.5*separate,TimeFlip=profile+.5*local[[0,2,1]])


if __name__=='__main__':run(FIRST,profiles)
