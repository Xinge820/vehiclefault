"""Label-based certificate only. No fitted models or optimized validation weights."""
from measure import ARMS,ROOT,B2,a,np,pd
def main():
    d=np.load(B2/'data/development.npz')
    ix,pair=a.matrices(d['val_u'],d['val_event'])
    labels=[]
    deltas=[]
    for arm,path in ARMS.items():
        for seed in a.SEEDS:
            folder=path/'fits/H120'/f'run{seed}'
            assert (folder/'verified.json').is_file()
            p=np.load(folder/'val.npz')
            np.testing.assert_array_equal(p['id'],d['val_id'])
            r=-a.areas(p['S'],a.END)[1]
            deltas.append((r[ix,None]-r[None,:])[pair])
            labels.append(f'{arm}-{seed}')
    D=np.stack(deltas)
    guaranteed=D.max(axis=0)<0
    # On a mixed pair with negative average difference choose a linear majorant.
    # For d>=0 it is >=1. For d<0 it is >=0 throughout the convex hull.
    use=(~guaranteed)&(D.mean(axis=0)<0)
    denom=-D[:,use].min(axis=0)
    assert (denom>0).all()
    credit=np.broadcast_to((~guaranteed).astype(float),D.shape).copy()
    credit[:,use]+=D[:,use]/denom
    assert (credit>=((D>0)+.5*(D==0))).all()
    upper=credit.mean(axis=1)
    print('Strict common misses',int(guaranteed.sum()),'linear bounds on',int(use.sum()),'other pairs')
    print('Bound on C for a single convex blend:',float(upper.max()))
    frame=pd.DataFrame(dict(vertex=labels,affine_bound=upper))
    frame.to_csv(ROOT/'certificate.csv',index=False)
if __name__=='__main__':
    main()
