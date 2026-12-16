"""B14b. Distill fold-excluded risk into the existing three rank-16 matrices."""
from fit14 import run,HERE,FIRST,np,step,expit,targets
import sys
ARMS=['Shared','Joint','Separate']


def auxiliary(tr):
    with np.load(HERE/'auxiliary.npz') as f:
        np.testing.assert_array_equal(tr['ids'],f['id'])
        z=f['z']
    return z


def shift_level(raw,hit,known):
    # Common calibration uses training events and completed non-event bins only.
    shift=0.
    for _ in range(12):
        p=expit(raw+shift)
        shift+=(hit.sum()-(known*p).sum())/(known*p*(1-p)).sum()
    return shift


def estimate(tr):
    x,r,w=tr['x'],tr['r'],tr['w']
    mean=tr['orig'].mean(0)
    logits=x@(w+mean)+tr['bias']
    aux=auxiliary(tr)
    hit,known=targets(tr['u'],tr['e'])
    raw=aux.mean(1)-logits.mean(1)
    ones=np.ones(len(x))
    common=step(x,raw,ones,df=512)
    # Blend equally with the original model. Re-estimate overall level on training histories.
    half=.5*common
    bias=shift_level(logits+(x@half)[:,None],hit,known)
    constant=step(x,ones,ones,df=1024)
    shared=mean+(half+constant*bias)[:,None]
    resid=raw-x@common
    joint,sep=[],[]
    for j in range(3):
        k=r==j
        adjust=step(x[k],resid[k],ones[k],df=128)
        joint.append(shared+.5*adjust[:,None])
        separate=step(x[k],raw[k],ones[k],df=512)
        sep.append(mean+(.5*separate+constant*bias)[:,None])
    return dict(Shared=np.stack([shared]*3),Joint=np.stack(joint),Separate=np.stack(sep))


if __name__=='__main__':
    run([int(i) for i in sys.argv[1:]] or FIRST,ARMS,estimate)
