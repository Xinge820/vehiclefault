"""Training vehicles only. Fold-held linear readout of the B15 targets."""
from base16 import *
import time


def read(i,k,meta):
    root=CACHE/f'run{i}'
    done=json.loads((root/'done.json').read_text())
    f=root/f'{k}.pt'
    assert done['source']==meta['source'] and done['files'][k]==digest(f)
    obj=torch.load(f,map_location='cpu',weights_only=True)
    q,d=fit.read(i,k,meta)
    for j in ['ids','age']:assert torch.equal(obj.pop(j),q[j])
    return obj,q,d


def labels(tr):
    v,fold=aux(tr)
    with np.load(B15/'horizons.npz') as f:
        np.testing.assert_array_equal(f['id'],tr['ids'])
        np.testing.assert_array_equal(f['fold'],fold)
        timing=f['z']
    return v.mean(1),timing-timing.mean(1,keepdims=True),fold


def crossfit(x,y,fold,pen=4096):
    # Center inside each training fold. Trace normalization shares the overall penalty.
    x=np.asarray(x,float)
    out=np.empty_like(y,dtype=float)
    for j in np.unique(fold):
        m=fold!=j
        a=x[m].mean(0)
        b=y[m].mean(0)
        out[~m]=(x[~m]-a)@ridge(x[m]-a,y[m]-b,pen)+b
    return out


def evaluate(i,x,y,r,fold,name):
    pred=crossfit(x,y,fold)
    rows=[]
    for j in range(3):
        for label,ix in [('level',slice(0,1)),('timing',slice(1,None))]:
            a=y[r==j,ix]
            residual=a-pred[r==j,ix]
            rows.append(dict(seed=i,layer=name,expert=j,target=label,n=len(a),width=x.shape[1],
                      rmse=np.sqrt(np.mean(residual**2)),r2=1-np.mean(residual**2)/np.mean((a-a.mean(0))**2)))
    return rows


def probe(i):
    tr=fit.training(i)
    level,time,fold=labels(tr)
    y=np.column_stack([level,time])
    layers=[]
    for k in TRAIN:
        obj,_,_=read(i,k,tr['meta'])
        obj.pop('patches')
        layers.append(obj)
    fields={key:torch.cat([a[key] for a in layers]).numpy() for key in layers[0]}
    fields['trunk']=tr['x']
    rows=[]
    for key,x in fields.items():
        rows.extend(evaluate(i,x,y,tr['r'],fold,key))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/f'probe{i}.csv',index=False)
    print(i,table[table.expert==1].pivot(index='layer',columns='target',values='r2').round(5),flush=True)


if __name__=='__main__':
    for i in SEEDS:
        for _ in range(300):
            if (CACHE/f'run{i}/done.json').exists():break
            time.sleep(2)
        probe(i)
