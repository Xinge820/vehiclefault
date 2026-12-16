"""Same split across initializations. Paired intervals resample vehicles, not seeds."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from compare import metrics
from train import HERE,PILOT

SEEDS=[42,1,2]
MODELS=['V2','LSTM','TimesNet']

def summarize(root):
    runs={s:root/f'run{s}' for s in SEEDS}
    tables=[]
    for seed,folder in runs.items():
        if seed!=42:
            # V1 is a single-seed reference. Do not impute it at other seeds.
            assert not (folder/'V1.npz').exists()
        metrics(folder)
        table=pd.read_csv(folder/'metrics.csv')
        tables.append(table[table.model.isin(MODELS)].assign(seed=seed))
    frame=pd.concat(tables)
    frame.to_csv(root/'initializations.csv',index=False)
    avg=frame.groupby('model')[['C120','C_same_length','AUC48','AUC120','IBS','Brier120','mean_risk']].agg(['mean','std'])
    avg.columns=['_'.join(c) for c in avg.columns]
    avg.to_csv(root/'summary.csv')
    print('Mean and across-initialization SD',avg.round(6).to_string())
    d=np.load(PILOT/'development.npz')
    t=d['val_u']
    ev=d['val_event']&(t<=120)
    pairs=t[ev,None]<t[None,:]
    rng=np.random.default_rng(420)
    n=len(t)
    w=rng.multinomial(n,np.ones(n)/n,size=1000).astype('float32')
    def sums(A):
        return ((w@A.T.astype('float32'))*w[:,ev]).sum(1,dtype=float)
    den=sums(pairs)
    value={}
    routes={}
    for name in MODELS:
        credit=np.zeros(pairs.shape)
        for seed,folder in runs.items():
            pred=np.load(folder/(name+'.npz'))
            np.testing.assert_array_equal(pred['id'],d['val_id'])
            risk=1-pred['S'][:,-1]
            z=risk[ev,None]-risk[None,:]
            credit+=pairs*((z>0)+.5*(z==0))
            if name=='V2':
                routes[seed]=pred['router']
                if seed==42:
                    teacher=pred['teacher']
                else:
                    np.testing.assert_array_equal(teacher,pred['teacher'])
        value[name]=credit/len(runs)
        np.testing.assert_allclose(value[name].sum()/pairs.sum(),avg.loc[name,'C120_mean'])
    differences=[]
    for other in ('TimesNet','LSTM'):
        diff=value['V2']-value[other]
        lo,hi=np.quantile(sums(diff)/den,[.025,.975])
        differences.append(dict(model='V2',other=other,mean_delta=diff.sum()/pairs.sum(),low=lo,high=hi))
    matched=pd.DataFrame(differences)
    print(matched.round(6).to_string(index=False))
    matched.to_csv(root/'paired_means.csv',index=False)
    agree=[]
    for a,b in combinations(runs,2):
        agree.append(dict(seed_a=a,seed_b=b,agreement=(routes[a]==routes[b]).mean(),kappa=cohen_kappa_score(routes[a],routes[b])))
    pd.DataFrame(agree).to_csv(root/'route_agreement.csv',index=False)
    print('Consistent expert for all three seeds:',int(((routes[1]==routes[2])&(routes[1]==routes[42])).sum()))
    for base in ('groups','routing'):
        grouped=pd.concat([pd.read_csv(folder/(base+'.csv')).assign(seed=seed) for seed,folder in runs.items()])
        grouped.to_csv(root/(base+'_seeds.csv'),index=False)
        print(grouped.to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=HERE)
    summarize(parser.parse_args().root)

