"""Paired training with the identical records and less clustered event exposure."""
from train20 import *
import train20


def spread(ix,medium,hit,n):
    ix=ix.copy()
    before=ix.copy()
    event=medium&hit
    for _ in range(len(ix)):
        count=event[ix].sum(1)
        swapped=False
        for a in np.flatnonzero(count>1):
            for j in np.flatnonzero(event[ix[a]]):
                like=(n<=18)==(n[ix[a,j]]<=18)
                choice=medium&~hit&like
                eligible=np.argwhere((count==0)[:,None]&choice[ix])
                if len(eligible):
                    b0,k=eligible[0]
                    ix[a,j],ix[b0,k]=ix[b0,k],ix[a,j]
                    swapped=True
                    break
            if swapped:break
        if not swapped:break
    np.testing.assert_array_equal(np.sort(before.ravel()),np.sort(ix.ravel()))
    np.testing.assert_array_equal(medium[ix],medium[before])
    np.testing.assert_array_equal(n[ix]<=18,n[before]<=18)
    return ix


def balanced(rows,i):
    logs=[]
    original=iter(schedule(rows,i))
    hashes=hashlib.sha256()
    initial=hashlib.sha256()
    for k in TRAIN:
        with np.load(ROOT.parent/f'length/cache/run{i}/{k}.npz') as q:
            for j in ['id','age','u','event']:np.testing.assert_array_equal(q[j],rows[k][j])
            n=q['n']
            m=(q['r']==1)&(n>=13)&(n<=24)
            hit=q['event']&(q['u']<=120)
        orig=[]
        for _ in range(16):
            name0,idx=next(original)
            assert k==name0
            orig.append(idx.cpu().numpy())
        x=np.stack(orig)
        initial.update(x.tobytes())
        y=spread(x,m,hit,n)
        hashes.update(y.tobytes())
        for a,b0 in zip(x,y):
            logs.append(dict(seed=i,step=len(logs),schedule=k,before=(m[a]&hit[a]).sum(),
                             after=(m[b0]&hit[b0]).sum(),moved=(a!=b0).sum()))
            yield k,torch.from_numpy(b0).cuda()
    p=ROOT/f'runs/Spread/run{i}'
    assert initial.hexdigest()==json.loads((ROOT/f'runs/Plain/run{i}/verified.json').read_text())['orders']
    pd.DataFrame(logs).to_csv(p/'balance.csv',index=False)


if __name__=='__main__':
    with patch.multiple(train20,ARMS=['Spread'],schedule=balanced):
        run(*prepare())
