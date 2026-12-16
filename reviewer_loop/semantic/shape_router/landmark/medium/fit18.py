"""A single restricted update of the E1 adapter, using training schedules only."""
from base18 import *
from scipy.special import expit
from scipy.linalg import solve, null_space

MAIN='Shield'
ARMS=[MAIN,'Free','Late','Broad']


def project(x,n):
    group=np.digitize(n,[13,19,25])
    return null_space(np.stack([x[group==j].mean(0) for j in range(4)]))


def update(x,n,z,u,event):
    P=project(x,n)
    X=x@P
    long=X[n>=25]
    protect=long.T@long/len(long)
    hit,known=fit.targets(u,event)
    p=expit(z)
    out={}
    for name in ARMS:
        mask=(n>=13)&(n<=(24 if name=='Broad' else 18))
        t=slice(3 if name=='Late' else 0,None)
        grad=(hit-known*p)[:,t].sum(1)[mask]
        h=(known*p*(1-p))[:,t].sum(1)[mask]
        v=X[mask]
        H=v.T@(v*h[:,None])
        reg=np.trace(H)/16*np.eye(len(H))
        if name!='Free':reg+=h.sum()*protect
        out[name]=.5*P@solve(H+reg,v.T@grad,assume_a='pos')
    return out


def estimate(d,score,seed):
    ck=checkpoint(seed)
    ref=torch.load(source(seed),map_location='cpu',weights_only=True)
    W=ref['state']['head_hazard.weight'].double().numpy().T
    A,B=ck['A'][1].double().numpy(),ck['B'][1].double().numpy()
    x=d['x'].astype(float)
    z=x@(W+8*B@A@W)+ref['offset'].double().numpy()+ref['state']['head_hazard.bias'].double().numpy()
    np.testing.assert_allclose(z.mean(1)-score,(z.mean(1)-score).mean(),atol=1e-8)
    updates=update(x,d['n'],z,d['u'],d['event'])
    rows=[]
    for name,v in updates.items():
        for j in range(4):
            m=np.digitize(d['n'],[13,19,25])==j
            y=x[m]@v
            np.testing.assert_allclose(y.mean(),0,atol=1e-9)
            rows.append(dict(seed=seed,arm=name,group=j,count=m.sum(),vehicles=len(np.unique(d['id'][m])),
                         events=(m&d['event']&(d['u']<=120)).sum(),sd=y.std(),mean=y.mean()))
    return updates,rows


def load(arm,i,k,d):
    if arm not in ARMS:return f.load(arm,i,k,d)
    with patch.multiple(f,ARMS=ARMS,ROOT=ROOT):
        return f.load(arm,i,k,d)


if __name__=='__main__':
    with patch.multiple(f,ROOT=ROOT,ARMS=ARMS,estimate=estimate):
        rows=[]
        for i in SEEDS:
            rows.extend(f.train(i))
            pd.DataFrame(rows).to_csv(OUT/'train.csv',index=False)
