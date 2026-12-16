"""Learn out-of-fold training risks for disjoint early, middle and late intervals."""
from common15 import *
from views15 import boost
from target14 import extract,fold_ids
BANDS=[slice(0,3),slice(3,7),slice(7,10)]


def main():
    X,ids,u,e=map(np.concatenate,zip(*(extract(k) for k in TRAIN)))
    fold=fold_ids(ids)
    hit,known=targets(u,e)
    V=np.concatenate([np.load(B13/f'inputs/parts_{k}.npz')['x'] for k in TRAIN])
    with np.load(HERE/'views.npz') as f:
        np.testing.assert_array_equal(ids,f['id'])
        np.testing.assert_array_equal(fold,f['fold'])
    X=np.column_stack([X,V])
    z=np.full(hit.shape,np.nan)
    for k in range(5):
        take=fold!=k
        assert not np.intersect1d(ids[take],ids[~take]).size
        for part in BANDS:
            z[~take,part]=boost(X,hit[:,part],known[:,part],take)
            print(k,part,hit[take,part].sum(),flush=True)
    assert np.isfinite(z).all()
    dest=HERE/'horizons.npz'
    if dest.exists():
        with np.load(dest) as f:
            for j,v in [('id',ids),('z',z),('fold',fold)]:np.testing.assert_array_equal(v,f[j])
    else:np.savez(dest,id=ids,z=z,fold=fold)


if __name__=='__main__':main()
