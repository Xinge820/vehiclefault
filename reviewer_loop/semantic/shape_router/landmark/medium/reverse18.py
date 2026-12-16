"""Exploratory protection of the reverse ordering on training vehicles."""
import fit18 as a
import score18 as sc
from fit18 import *
EXTRA=['Hold','Tail','Balance']
DEST=OUT/'reverse'


def risk_derivative(z):
    S=np.exp(-np.logaddexp(0.,z).cumsum(1))
    w=np.full(10,12.)
    w[-1]=6.
    return -6-S@w,(S*expit(z).cumsum(1))@w


def reverse_gradient(d,x,z):
    risk,J=risk_derivative(z)
    np.testing.assert_allclose(-risk,s.a.restricted_mean(np.exp(-np.logaddexp(0.,z).cumsum(1))))
    y=np.zeros(len(x))
    count=0
    for k in range(4):
        ids=np.flatnonzero((d['schedule']==k)&(d['n']>=13))
        ix,p=s.a.matrices(d['u'][ids],d['event'][ids])
        L=d['n'][ids]>=25
        i,j=np.where(p&L[ix,None]&~L[None,:])
        left,right=ids[ix[i]],ids[j]
        assert np.all(d['id'][left]!=d['id'][right])
        v=expit(risk[left]-risk[right])
        for ind,sign in [(left,1),(right,-1)]:
            y+=np.bincount(ind,sign*v*(1-v),minlength=len(x))
        count+=len(left)
    return (y*J)@x/count,J,count


def estimate2(d,score,seed):
    rows=[]
    def revised(x,n,z,u,event):
        grad,J,num=reverse_gradient(d,x,z)
        other=[x[m].T@J[m]/m.sum() for m in [band(n)==1,band(n)==2]]
        out={}
        base=project(x,n)
        for extra,arms in [([],[('Hold','Shield'),('Tail','Late')]),(other,[('Balance','Late')])]:
            P=base@null_space(np.stack([grad,*extra])@base)
            with patch.object(a,'project',return_value=P):
                vals=update(x,n,z,u,event)
            for name,key in arms:
                v=vals[key]
                np.testing.assert_allclose(grad@v,0,atol=1e-10)
                y=x@v
                rows.append(dict(arm=name,seed=seed,pairs=num,gradient=grad@v,
                        med_risk=other[0]@v,long_risk=other[1]@v,sd=y.std()))
                out[name]=v
        return out
    with patch.object(a,'update',new=revised):
        result,_=estimate(d,score,seed)
    return result,rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with patch.multiple(f,ROOT=ROOT,ARMS=EXTRA,estimate=estimate2):
        rows=[]
        for i in SEEDS:
            rows.extend(f.train(i))
            pd.DataFrame(rows).to_csv(DEST/'train.csv',index=False)
    with patch.multiple(a,ARMS=EXTRA),patch.multiple(sc,OUT=DEST,MAIN=EXTRA[0],ARMS=EXTRA,MODELS=sc.REF+EXTRA):
        sc.summarize()
