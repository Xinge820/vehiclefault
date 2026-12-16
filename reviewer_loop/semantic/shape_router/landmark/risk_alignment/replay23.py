"""Fixed predictions and pure fusion perturbations; never change the route."""
from base23 import *
from probe21 import capture,shuffle,changed as plain
from replay22 import changed
from predict23 import Joint


def run():
    rows,_,_,_,_=b.prepare()
    ctx=cache_for('parts',rows,'cuda')
    stats=[]
    for arm in ARMS:
        model=Joint(arm,SEEDS[0])
        for i in SEEDS:
            if i!=SEEDS[0]:model.load(i)
            folder=ROOT/f'fixed/{arm}/run{i}'
            folder.mkdir(parents=True,exist_ok=True)
            for j,k in enumerate(KEYS[1:]):
                d=rows[k]
                q=capture(model,d,ctx[k])
                r=q['r'].cpu().numpy()
                n=d['dense'][1].sum(1).cpu().numpy()
                with np.load(ROOT/f'runs/{arm}/run{i}/{k}.npz') as v:
                    for key in ['id','age']:np.testing.assert_array_equal(v[key],d[key])
                    np.testing.assert_array_equal(r,v['router'])
                    np.testing.assert_array_equal(q['z'].cpu().numpy(),v['forced'][np.arange(len(r)),r])
                perm=shuffle(r,n,3100+i*4+j)
                p=torch.as_tensor(perm,device='cuda')
                if arm=='RankFiLM':
                    pred,_=changed(model,q,p)
                    del pred['FlatGate']
                else:
                    # Only keep the original and full semantic shuffle from B21.
                    test=plain(model,q,torch.zeros_like(q['c'][0]),p,1.)
                    pred={key:test[key] for key in ('Original','Shuffle')}
                np.savez(folder/(k+'.npz'),id=d['id'],age=d['age'],router=r,**pred)
                stats.append(dict(arm=arm,seed=i,schedule=k,n=len(r),
                    unchanged=(perm==np.arange(len(r))).sum()))
            print('Replayed',arm,i,flush=True)
            pd.DataFrame(stats).to_csv(OUT/'permutation.csv',index=False)
        del model


if __name__=='__main__':run()
