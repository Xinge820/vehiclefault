"""Describe teacher agreement and expert usage on the same held-out-from-training vehicles."""
import argparse
import numpy as np
import pandas as pd
from dual_scores import HERE,folder,ARMS,DATA


def run(arms,save):
    d=np.load(DATA)
    records=[];score=[]
    for arm in arms:
        for seed in (42,1,2):
            with np.load(folder(arm,seed)/'val.npz') as p:
                np.testing.assert_array_equal(p['id'],d['val_id'])
                target,route=p['teacher'].reshape(-1),p['router'].reshape(-1)
            assert target.shape==route.shape==(2941,)
            assert np.isin(route,[0,1,2]).all() and np.isin(target,[0,1,2]).all()
            confusion=np.bincount(target*3+route,minlength=9).reshape(3,3)
            assert (confusion.sum(1)>0).all()
            recall=confusion.diagonal()/confusion.sum(1)
            for i in range(3):
                records.append(dict(arm=arm,seed=seed,teacher=i,n=confusion[i].sum(),recall=recall[i],
                    expert0=confusion[i,0],expert1=confusion[i,1],expert2=confusion[i,2]))
            score.append(dict(arm=arm,seed=seed,accuracy=np.mean(target==route),macro_recall=recall.mean(),
                             teacher1=int((target==1).sum()),route1=int((route==1).sum()),correct1=confusion[1,1]))
    rows=pd.DataFrame(score)
    print(rows.to_string(index=False))
    if save:
        (HERE/'reports').mkdir(exist_ok=True)
        rows.to_csv(HERE/'reports/route_agreement.csv',index=False)
        pd.DataFrame(records).to_csv(HERE/'reports/confusion.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=ARMS)
    p.add_argument('--save',action='store_true')
    opts=p.parse_args()
    run(opts.arms,opts.save)
