"""Which local statistics have support in grouped training-only diagnostics?"""
import numpy as np
from signal8 import HERE,TRAIN,block,BASE,compare


def design(key):
    d=block(key,True)
    m=d['valid']
    with np.load(BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(d['id'],f['id'])
        x=np.concatenate([d['x'][:,:,:-16],f['x'],d['x'][:,:,-16:]],-1)
    x[:,:,2:99]=np.sqrt(x[:,:,2:99])
    n=m.sum(1)
    base=np.c_[x.sum(1,dtype='d')/n[:,None],x[np.arange(len(n)),n-1]]
    # Work from the right, exactly as in training. Channels 99:186 are static.
    idx=np.arange(32)[None,:]-32+n[:,None]
    row,col=np.nonzero(idx>=0)
    names=np.r_[2:99,188:230,258:274]
    patches=np.zeros((len(x),32,len(names)),dtype='f')
    patches[row,col]=x[row,idx[row,col]][:,names]
    z=patches.reshape(len(x),8,4,-1)
    mask=(idx>=0).reshape(len(x),8,4,1)
    counts=mask.sum(2).clip(1).astype('f')
    mu=z.sum(2)/counts
    valid=(counts>1)
    def avg(v):
        return (v*valid).sum(1)/valid.sum(1).clip(1)
    local_sd=np.sqrt(((z-mu[:,:,None,:])**2*mask).sum(2)/counts)
    diff=np.diff(z,axis=2)*mask[:,:,:-1]
    return (d['u'],d['event'],d['id'],base,avg(local_sd),avg(np.abs(diff).sum(2)/(counts-1).clip(1)),
            avg(z[:,:,-1]-mu),local_sd[:,-1])


def run():
    data=[design(key) for key in TRAIN]
    u,e,ids,base,sd,change,trend,recent=map(np.concatenate,zip(*data))
    extra=dict(base=sd[:,:0],patch_sd=sd,patch_change=change,patch_trend=trend,
                       last_sd=recent)
    compare({k:np.c_[base,v] for k,v in extra.items()},u,e,ids,
            [len(d[0]) for d in data],HERE/'patch.csv')


if __name__=='__main__':
    run()
