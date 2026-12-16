"""Extra diagnostic: isolate conditional expert differences from common calibration."""
from fit14 import np,step,run,project,SEEDS,targets,expit
from final14 import final

ARMS=['Contrast','Timing']


def contrast(tr):
    x,r=tr['x'],tr['r']
    base=final(tr)
    common=base['Tied'][0]
    z=x@(tr['w']+common)+tr['bias']
    P=project(x,z.mean(1))
    contrast=common+P@(base['Balanced']-common)
    hit,known=targets(tr['u'],tr['e'])
    p=expit(z)
    fisher=p*(1-p)
    axis=np.arange(10,dtype=float)
    axis-=np.average(axis,weights=p.sum(0))
    axis/=np.sqrt(np.average(axis**2,weights=p.sum(0)))
    score=(hit-known*p)@axis
    info=(known*fisher)@(axis**2)
    g=score-info*(score.sum()/info.sum())
    const=step(x,np.ones(len(x)),np.ones(len(x)),df=1024)
    adjustments=[]
    for j in range(3):
        mask=r==j
        beta=g[mask].sum()/(info[mask].sum()+4*100)
        adjustments.append(beta*np.outer(const,axis))
    return dict(Contrast=contrast,Timing=contrast+np.stack(adjustments))


if __name__=='__main__':run(SEEDS,ARMS,contrast)
