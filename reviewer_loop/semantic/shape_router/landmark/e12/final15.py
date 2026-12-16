"""Train one common risk update and group-specific time profiles. No new inference inputs."""
from fit15 import *
from temporal15 import profiles
from transfer14 import shift_level

MAIN='Phase'
ARMS=['Phase','Same','Mix','Flip','TimeGroup','TimeShared','TimeFlip']


def shuffle_groups(r,lengths,rng):
    result=r.copy()
    for ix in np.split(np.arange(len(r)),np.cumsum(lengths)[:-1]):
        g=ix[r[ix]!=0]
        result[g]=rng.permutation(r[g])
        np.testing.assert_array_equal(np.bincount(result[ix],minlength=3),np.bincount(r[ix],minlength=3))
    return result


def estimate(tr):
    x,r,w=tr['x'],tr['r'],tr['w']
    v,fold=aux(tr)
    y=v.mean(1)
    A,_,_=common(tr,y,pen=4096)
    m=tr['orig'].mean(0)
    z=x@(w+m)+tr['bias']
    half=.5*ridge(x,y-z.mean(1),4096)
    level=shift_level(z+(x@half)[:,None],*targets(tr['u'],tr['e']))
    constant=ridge(x,np.ones(len(x)),1024)
    shared=.5*A+.5*(m+(half+constant*level)[:,None])
    with np.load(HERE/'horizons.npz') as f:
        np.testing.assert_array_equal(f['id'],tr['ids'])
        np.testing.assert_array_equal(fold,f['fold'])
        timing=f['z']-(x@(w+shared)+tr['bias'])
    timing-=timing.mean(1,keepdims=True)
    main=ridge(x,timing,4096)
    resid=timing-x@main
    base=shared+.5*main
    def trained(route):
        rows=[]
        for j in range(3):
            keep=route==j
            local=.5*ridge(x[keep],resid[keep],512)
            np.testing.assert_allclose(local.sum(1),0,atol=1e-9)
            rows.append(base+local)
        return np.stack(rows)
    perm=shuffle_groups(r,[len(block(k)['id']) for k in TRAIN],np.random.default_rng(2031+tr['seed']))
    actual=trained(r)
    result=dict(Phase=actual,Same=np.stack([base]*3),Mix=trained(perm),Flip=actual[[0,2,1]])
    prior=profiles(tr)
    result.update({a:prior[a] for a in ARMS if a in prior})
    return result


if __name__=='__main__':run(SEEDS,estimate,train=True)
