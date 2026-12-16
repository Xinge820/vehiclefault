"""Training roster only. A non-neural signal diagnostic, not a candidate for the paper."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor
ROOT=Path(__file__).resolve().parent
B2=ROOT.parent/'b2'
sys.path.insert(0,str(B2))
from analyze import simple

def summary(x,valid):
    n=valid.sum(1)
    last=x[np.arange(len(x)),n-1]
    mean=x.sum(1)/n[:,None]
    sd=np.sqrt(np.maximum(0,(x*x).sum(1)/n[:,None]-mean**2))
    return np.column_stack([last,mean,sd]).astype('f')

def main():
    d=np.load(B2/'data/development.npz')
    v=d['train_valid']
    age=d['train_age']
    u=d['train_u']
    e=d['train_event']
    hit=e & (u<=120)
    x=d['train_x']
    ext=np.load(ROOT/'extra.npz')['train_extra']
    np.testing.assert_array_equal(d['train_id'],np.load(ROOT/'extra.npz')['train_id'])
    # Values are B2/B3 representations standardized on the development training pool.
    # Fold splits are a diagnostic of learnable signal given these fixed representations.
    base=summary(x,v)
    levels=np.c_[base,summary(ext,v),d['train_timing'],age]
    rows=[]
    for label,X in [('base',base),('augmented',levels)]:
        fold=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        for j,(tr,te) in enumerate(fold.split(X,hit)):
            model=XGBRegressor(objective='survival:cox',tree_method='hist',max_depth=3,
                        n_estimators=150,learning_rate=.05,subsample=.85,colsample_bytree=.8,
                        min_child_weight=8,reg_lambda=5,n_jobs=5,random_state=42)
            y=np.where(hit,u,-np.minimum(u,120.))
            model.fit(X[tr],y[tr])
            r=model.predict(X[te],output_margin=True)
            c=simple(r,u[te],e[te])
            rows.append(dict(arm=label,fold=j,n=len(te),events=hit[te].sum(),C=c))
            print(rows[-1])
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'probe.csv',index=False)
    print(frame.groupby('arm').C.agg(['mean','std']))
if __name__=='__main__':
    main()
