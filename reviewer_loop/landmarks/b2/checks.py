"""Validation of the protocol and paired C estimator with hand-checkable examples."""
import numpy as np
from pathlib import Path
from analyze import areas, simple, boot, weights, load, ROOT, END
from schedule_tests import check_data

def reference(r,t,e,h=120):
    credits=[]
    for i in range(len(t)):
        for j in range(len(t)):
            if t[i]<t[j] and t[i]<=h and e[i]:
                credits.append(float(r[i]>r[j])+.5*(r[i]==r[j]))
    return np.mean(credits)

if __name__=='__main__':
    t=np.array([4,8,8,120,125,145,190])
    e=np.array([1,0,1,1,1,1,0],bool)
    r=np.array([7,2,2,1,0,4,2])
    for h in [120,500]:
        np.testing.assert_allclose(simple(r,t,e,h),reference(r,t,e,h))
        w=np.array([[1,1,1,1,1,1,1],[2,1,2,0,1,0,1]],dtype='f')
        c,sim,_=boot([r],t,e,h,w)
        for row,s in zip(w,sim):
            i=np.arange(len(t)).repeat(row.astype(int))
            np.testing.assert_allclose(reference(r[i],t[i],e[i],h),s)
    x=np.array([[.8,.5,.2],[1.,1.,1.]])
    m,b,s=areas(x,np.array([20.,100.,160.]))
    np.testing.assert_allclose(m,[18+52+21,160])
    np.testing.assert_allclose(b,[18+52+9,120])
    np.testing.assert_allclose(s[:,-1],[.4,1.])
    print('Strict ordering, event-at-horizon, ties, paired resampling, interpolation and restricted means passed.')
    check_data()
    d,ages=load('H120')
    u,e=d['val_u'],d['val_event']
    for name,v in [('negative age',-ages),('lag',d['val_timing'][:,2]),('n',d['val_timing'][:,1])]:
        print(name,'C120',simple(v,u,e),'all',simple(v,u,e,np.inf))
    print('Total-age clock baseline',simple(-ages,(u+ages).round(6),e,np.inf))
    print('Observed cases among 120:',(e&(u<=120)).sum(),'total',e.sum())
