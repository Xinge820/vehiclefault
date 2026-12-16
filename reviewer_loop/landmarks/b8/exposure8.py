"""Within-patch interaction candidates. Use the B7 channels only in training folds."""
import json
import numpy as np
from signal8 import HERE,TRAIN,block,BASE,compare

WIDTHS=(10,10,11,10,20,36)


def summarize(key):
    d=block(key,True)
    m=d['valid']
    with np.load(BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(d['id'],f['id'])
        extra=f['x']
    x=np.concatenate([d['x'][:,:,:-16],extra,d['x'][:,:,-16:]],-1)
    p=x[:,:,2:99]
    n=m.sum(1)
    w=m/n[:,None]
    def avg(v):
        return np.einsum('ntc,nt->nc',v,w)
    transform=json.loads((HERE.parent/'b3/scaler.json').read_text())
    sd=np.array(transform['scale'],dtype='f')[4:20:3]
    rate=extra[:,:,4:20:3]*sd
    # Centered log rate, winsorized to avoid extreme one-record changes.
    multiplier=np.repeat(np.exp(rate.clip(-4,2)),WIDTHS,axis=-1)
    dt=np.expm1(x[:,:,1:2])
    r=np.sqrt(p)
    base=avg(x)
    base[:,2:99]=avg(r)
    # Stable, time-weighted and per-reading exposure summaries.
    end=x[np.arange(len(x)),n-1].copy()
    end[:,2:99]=r[np.arange(len(x)),n-1]
    return (d['u'],d['event'],d['id'],base,end,avg(np.sqrt(p*multiplier)),
            np.sqrt(avg(p*multiplier*dt)),np.sqrt(avg(p*multiplier*dt)/avg(dt).clip(.01)),
            np.sqrt(avg(p*dt)/avg(dt).clip(.01)),np.sqrt((avg(p)-avg(r)**2).clip(0)))


def run():
    data=[summarize(k) for k in TRAIN]
    u,e,ids,base,end,level,total,exposure,time,variation=map(np.concatenate,zip(*data))
    groups=dict(base=np.c_[base,end],per_reading=np.c_[base,end,level],
                      count=np.c_[base,end,total],rate=np.c_[base,end,exposure],
                      time=np.c_[base,end,time],variation=np.c_[base,end,variation])
    compare(groups,u,e,ids,
            [len(d[0]) for d in data],HERE/'exposure.csv')


if __name__=='__main__':
    run()
