"""Training-only constraints within the reference risk distribution."""
import fit18 as a
import score18 as sc
from fit18 import *
from reverse18 import risk_derivative
NAMES2=['Quartile','LocalRisk']
DEST=OUT/'strata'


def partitions(n,risk):
    group=np.digitize(n,[13,19,25])
    parts=[]
    for j in range(4):
        ids=np.flatnonzero(group==j)
        parts.extend(np.array_split(ids[np.argsort(risk[ids],kind='stable')],4))
    return parts


def estimate3(d,score,seed):
    rows=[]
    def revised(x,n,z,u,event):
        risk,J=risk_derivative(z)
        bins=partitions(n,risk)
        K=np.stack([x[g].mean(0) for g in bins])
        R=np.stack([x[g].T@J[g]/len(g) for g in bins])
        out={}
        for name,mat in zip(NAMES2,[K,np.vstack([K,R])]):
            P=null_space(mat)
            with patch.object(a,'project',return_value=P):
                v=update(x,n,z,u,event)['Late']
            np.testing.assert_allclose(mat@v,0,atol=1e-9)
            y=x@v
            rows.append(dict(arm=name,seed=seed,logit_max=abs(K@v).max(),
                             risk_max=abs(R@v).max(),sd=y.std()))
            out[name]=v
        return out
    with patch.object(a,'update',new=revised):
        result,_=estimate(d,score,seed)
    return result,rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with patch.multiple(f,ROOT=ROOT,ARMS=NAMES2,estimate=estimate3):
        rows=[]
        for i in SEEDS:
            rows.extend(f.train(i))
            pd.DataFrame(rows).to_csv(DEST/'train.csv',index=False)
    with patch.multiple(a,ARMS=NAMES2),patch.multiple(sc,OUT=DEST,MAIN=NAMES2[0],ARMS=NAMES2,MODELS=sc.REF+NAMES2):
        sc.summarize()
