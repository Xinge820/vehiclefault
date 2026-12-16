"""Keep predicted logit level and selectively retain the original time profile."""
from retain16 import *

MAIN='Anchor'
ARMS=[MAIN,'Level','E1Only','NoWrite','Tied','Reverse']


def anchor(D,ref,groups):
    out=D.copy()
    for j in groups:
        out[j]=ref+(D[j]-ref).mean(1,keepdims=True)
    np.testing.assert_allclose(out.mean(2),D.mean(2),atol=1e-12)
    return out


def fit_seed(i):
    tr,inputs,h=data(i)
    D,_=adapters(tr)
    ref=tr['orig'].mean(0)
    st=initial(tr)
    save('NoWrite',tr,st,anchor(D,ref,[0,1]),inputs,{k:q for k,(_,q,d) in inputs.items()})
    label=components(tr)[:,:1]
    updated=update(st,*preserve(tr,h,label))
    states={k:transform(updated,a,q) for k,(a,q,d) in inputs.items()}
    x=torch.cat([states[k]['x'] for k in TRAIN]).double().numpy()
    D,S=adapters(dict(tr,x=x))
    mats={'Level':D,MAIN:anchor(D,ref,[0,1]),'E1Only':anchor(D,ref,[1]),
          'Tied':anchor(S,ref,[0,1,2]),'Reverse':anchor(D,ref,[0,2])}
    for name,m in mats.items():save(name,tr,updated,m,inputs,states)
    report(i,['Balanced','Both',*ARMS])
    latent(i,tr,h)


def latent(i,tr,h):
    # Refit the write and the readout excluding each fold. Idealized linear update,
    # without the rounding that is used for all actual survival evaluations.
    y,t,fold=labels(tr)
    target=np.column_stack([y,t])
    out=np.zeros_like(target)
    x=tr['x']
    for k in range(5):
        a=fold!=k
        b=~a
        assert not np.intersect1d(tr['ids'][a],tr['ids'][b]).size
        dw,db=preserve(dict(tr,x=x[a]),h[a],y[a,None])
        z=x+h@dw+db
        u,v=z[a].mean(0),target[a].mean(0)
        out[b]=(z[b]-u)@ridge(z[a]-u,target[a]-v,4096)+v
    rows=[]
    for j in range(3):
        m=tr['r']==j
        for name,ix in [('level',slice(0,1)),('timing',slice(1,None))]:
            a=target[m,ix]
            err=np.mean((a-out[m,ix])**2)
            rows.append(dict(seed=i,layer='write',expert=j,target=name,n=len(a),width=x.shape[1],
                             rmse=np.sqrt(err),r2=1-err/np.mean((a-a.mean(0))**2)))
    pd.DataFrame(rows).to_csv(OUT/f'write{i}.csv',index=False)


if __name__=='__main__':
    for i in SEEDS:fit_seed(i)
    probes=pd.concat([pd.read_csv(OUT/f'{stage}{i}.csv') for i in SEEDS for stage in ['probe','write']])
    probes.to_csv(OUT/'probes.csv',index=False)
    from decompose16 import compare
    compare(ARMS,SEEDS,'decomposition')
    print('B16 complete',flush=True)
