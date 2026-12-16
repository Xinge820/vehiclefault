"""Move the mean logit correction into the common linear head at initialization."""
import numpy as np


def decompose(W,B,A):
    W,B,A=[np.asarray(x,dtype=np.float64) for x in (W,B,A)]
    rank=B.shape[2]
    if W.shape[1]>rank:raise ValueError('Output exceeds adapter rank')
    old=8*B@A@W
    base=W+old.mean(axis=0)
    residual=old-old.mean(axis=0)
    if np.linalg.matrix_rank(base)!=base.shape[1]:raise ValueError('Rank-deficient head')
    # Factor the small 256 x 10 logit maps, then project back to the original head.
    inv=np.linalg.pinv(base)
    left=np.zeros_like(B)
    right=np.zeros_like(A)
    for j,delta in enumerate(residual):
        # Factor only the nonzero subspace. Keep null rows of A live for training.
        q,r=np.linalg.qr(inv.T,mode='reduced')
        u,s,v=np.linalg.svd(delta@r.T/8,full_matrices=False)
        n=len(s)
        left[j,:,:n]=u*np.sqrt(s)
        right[j,:n,:]=np.sqrt(s)[:,None]*(v@q.T)
        right[j,n:,:]=A[j,n:,:]
    out=[y.astype('f') for y in (base,left,right)]
    new,b,a=[x.astype(float) for x in out]
    maps=8*b@a@new
    np.testing.assert_allclose(new+maps,W+old,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(maps.mean(axis=0),0,rtol=0,atol=1.e-6)
    return out
