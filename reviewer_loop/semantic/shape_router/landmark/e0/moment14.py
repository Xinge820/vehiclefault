"""Restore the B13 training logit level and spread after cross-fitted distillation."""
from fit14 import np,run,step,FIRST
from transfer14 import auxiliary
import sys
ARMS=['MomentShared','Moment']


def moment(tr):
    x,r,w=tr['x'],tr['r'],tr['w']
    mean=tr['orig'].mean(0)
    risk=x@(w+mean).mean(1)
    y=auxiliary(tr).mean(1)-tr['bias'].mean()
    ones=np.ones(len(x))
    # Full common projection followed by residual fits per actual expert.
    common=step(x,y-risk,ones,df=512)
    pooled=risk+x@common
    resid=y-pooled
    c=step(x,ones,ones,df=1024)
    ratio=risk.std()/pooled.std()
    correction=common*ratio+(ratio-1)*(w+mean).mean(1)
    correction+=c*(risk.mean()-ratio*pooled.mean())
    shared=mean+correction[:,None]
    mats=[]
    for j in range(3):
        k=r==j
        local=step(x[k],resid[k],ones[k],df=128)
        mats.append(shared+ratio*local[:,None])
    return dict(MomentShared=np.stack([shared]*3),Moment=np.stack(mats))


if __name__=='__main__':run([int(i) for i in sys.argv[1:]] or FIRST,ARMS,moment)
