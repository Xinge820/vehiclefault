"""Exploratory rank correction preserving level, risk slope and age slope per length band."""
import fit17 as f
import score17 as sc
from fit17 import np,solve,expit,pd,SEEDS,OUT
from scipy.linalg import null_space
from unittest.mock import patch

EXTRA=['Guard','Close']


def space(d,score):
    x=d['x'].astype(float)
    g=f.band(d['n'])
    columns=[]
    for j in range(3):
        m=g==j
        columns.append(x[m].mean(0))
        for v in (score,d['age']):
            u=v[m].astype(float)
            columns.append(x[m].T@(u-u.mean())/len(u))
    return null_space(np.array(columns))


def estimate(d,score,seed):
    x=d['x'].astype(float)
    g=f.band(d['n'])
    P=space(d,score)
    l,r=f.pairs(d,False,seed)
    diff=(x[l]-x[r])@P
    p=expit(score[l]-score[r])
    result,rows={},[]
    for name,w in [('Guard',1.),('Close',p*(1-p))]:
        a=diff.T@(diff*(w*p*(1-p))[:,None])
        v=.5*P@solve(a+np.trace(a)/8*np.eye(len(a)),diff.T@(w*(1-p)),assume_a='pos')
        y=x@v
        for j in range(3):
            m=g==j
            for z in (np.ones(len(x)),score,d['age']):
                np.testing.assert_allclose(y[m]@z[m]/m.sum(),0,atol=1e-9)
        rows.append(dict(seed=seed,arm=name,pairs=len(l),mid_first=int((g[l]==1).sum()),
                         sd=y.std(),mid=y[g==1].mean(),long=y[g==2].mean(),short=y[g==0].mean()))
        result[name]=v
    return result,rows


if __name__=='__main__':
    dest=OUT/'guard'
    dest.mkdir(exist_ok=True)
    with patch.multiple(f,ARMS=EXTRA,estimate=estimate):
        rows=[]
        for i in SEEDS:rows.extend(f.train(i))
        pd.DataFrame(rows).to_csv(dest/'train.csv',index=False)
        with patch.multiple(sc,OUT=dest,MAIN='Guard',ARMS=EXTRA,MODELS=sc.REF+EXTRA):
            sc.summarize()
