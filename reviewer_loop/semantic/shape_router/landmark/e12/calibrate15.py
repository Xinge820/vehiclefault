"""Cross-validation of residual fits on training-only scores by whole vehicle."""
from fit15 import *
from scipy.linalg import eigh

PEN=[128,512,4096,65536]
NAMES=['Direct','Centered','Tilt','Matched','Shared']
def choose(x,y,fold,r):
    records=[]
    for j in [-1,0,1,2]:
        take=(r>=0) if j<0 else (r==j)
        err=np.zeros(len(PEN))
        for i in range(5):
            train=take&(fold!=i)
            test=take&(fold==i)
            H=x[train].T@x[train]
            spec,U=eigh(H)
            rhs=U.T@(x[train].T@y[train])
            den=spec[:,None]+np.trace(H)/np.array(PEN)
            pred=(x[test]@U)@(rhs[:,None]/den)
            err+=((pred-y[test,None])**2).sum(0)
        for a,v in zip(PEN,err):
            records.append(dict(group=j,pen=a,rmse=np.sqrt(v/take.sum()),pick=a==PEN[np.argmin(err)]))
    return pd.DataFrame(records)


def estimates(tr):
    x,w,r=tr['x'],tr['w'],tr['r']
    V,fold=aux(tr)
    mean=tr['orig'].mean(0)
    old=(w+mean).mean(1)
    y=V.mean(1)-tr['bias'].mean()
    score=x@old
    residual=y-score
    tab=choose(x,residual,fold,r)
    pen=tab[tab.pick].set_index('group').pen
    OUT.mkdir(exist_ok=True)
    tab.to_csv(OUT/f"mimic{tr['seed']}.csv",index=False)
    one=ridge(x,np.ones(len(x)),65536)
    pooled=old+.5*ridge(x,residual,pen[-1])
    s=x@pooled
    ratio=score.std()/s.std()
    shared=pooled*ratio+one*(score.mean()-ratio*s.mean())
    A=mean+(shared-old)[:,None]
    stacks={n:[] for n in NAMES}
    for j in range(3):
        m=r==j
        local=old+.5*ridge(x[m],residual[m],pen[j])
        d=(local-pooled)*ratio
        centered=d-one*(x[m]@d).mean()
        h=x[m]@shared
        # Hold the mean and spread to those of the common fit in this group.
        u=x[m]@(shared+centered)
        tilt=(shared+centered)*(h.std()/u.std())+one*(h.mean()-u.mean()*h.std()/u.std())-shared
        matched=(shared+centered)*(score[m].std()/u.std())+one*(score[m].mean()-u.mean()*score[m].std()/u.std())-shared
        for name,a in zip(NAMES,[d,centered,tilt,matched,0*d]):
            stacks[name].append(A+a[:,None])
    return {k:np.stack(v) for k,v in stacks.items()}


if __name__=='__main__':run(FIRST,estimates)
