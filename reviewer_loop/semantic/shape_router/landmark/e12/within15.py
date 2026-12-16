"""Separate vehicle means and changes across scheduled training inspections."""
from fit15 import *


def within(ids,z):
    _,group,count=np.unique(ids,return_inverse=True,return_counts=True)
    means=np.zeros((len(count),*z.shape[1:]),float)
    np.add.at(means,group,z)
    means/=count.reshape((-1,)+(1,)*(z.ndim-1))
    return z-means[group]


def geometry(tr):
    V,fold=aux(tr)
    x,r=tr['x'],tr['r']
    y=V.mean(1)
    mean=tr['orig'].mean(0)
    old=(tr['w']+mean).mean(1)
    residual=y-tr['bias'].mean()-x@old
    d=within(tr['ids'],np.column_stack([x,residual]))
    return x,r,old,residual,d[:,:-1],d[:,-1]


def basefit(tr,geo,weight=1.,pen=4096):
    x,r,old,res,dx,dy=geo
    # One copy at observation level, one copy with between-vehicle variation removed.
    a=np.sqrt(weight)
    common=ridge(np.vstack([x,a*dx]),np.r_[res,a*dy],pen)
    new=old+.5*common
    score=x@old
    pooled=x@new
    ratio=score.std()/pooled.std()
    one=ridge(x,np.ones(len(x)),65536)
    scaled=new*ratio+one*(score.mean()-ratio*pooled.mean())
    A=tr['orig'].mean(0)+(scaled-old)[:,None]
    return A,common,ratio


def delta(tr,geo,base,kind='change',route=None,pen=512):
    x,r,old,res,dx,dy=geo
    A,common,ratio=base
    r=r if route is None else route
    xx,yy=(dx,dy) if kind=='change' else (x,res)
    leftover=yy-xx@common
    P=fit.project(x,x@(tr['w']+A).mean(1))
    parts=[]
    for j in range(3):
        take=r==j
        adjustment=ridge(xx[take]@P,leftover[take],pen)
        parts.append(P@adjustment)
    parts=np.stack(parts)
    return .5*ratio*(parts-np.average(parts,axis=0,weights=np.bincount(r)))[:,:,None]


def estimates(tr):
    geo=geometry(tr)
    base=basefit(tr,geo)
    A=base[0]
    diff=delta(tr,geo,base)
    return dict(Within=A+diff,WithinPool=np.stack([A]*3),
                Level=A+delta(tr,geo,base,'level'),
                WithinReverse=A+diff[[0,2,1]])


if __name__=='__main__':run(FIRST,estimates)
