"""Read-only provenance check. No ages, features, thresholds or models are fitted."""
from pathlib import Path
import hashlib
import json
import pickletools
import zipfile
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from src.data.scania_survival import administrative_label, absolute_target
FORMAL=Path('/mnt/e/FailreDetect-V2/result/unified_architecture_ablation_formal')
TIME='length_of_study_time_step'
EVENT='in_study_repair'


def extract(path):
    # Parse only the primitive fields needed for the audit, never execute a pickle.
    with zipfile.ZipFile(path) as z:
        data=z.read(next(n for n in z.namelist() if n.endswith('/data.pkl')))
    ops=[(op.name,x) for op,x,pos in pickletools.genops(data)]
    ids={}
    for key in ['train_vids','selection_val_vids','survival_test_vids']:
        start=ops.index(('BINUNICODE',key))+1
        stop=next(i for i in range(start,len(ops)) if ops[i][0] in ['BINUNICODE','SETITEMS','STOP'])
        ids[key]=[x for op,x in ops[start:stop] if op.startswith('BININT')]
    edges=next(x for op,x in ops if op=='BINUNICODE' and len(x)==408)
    def scalar(key):
        j=ops.index(('BINUNICODE',key))
        assert ops[j+2][0]=='BINFLOAT'
        return ops[j+2][1]
    horizon=scalar('T_max')
    assert horizon==scalar('global_T_max')
    return ids,np.frombuffer(edges.encode('latin1'),dtype='<f8'),horizon


def counts(name,t,e,h):
    y,d=map(np.asarray,zip(*(administrative_label(time,event,h) for time,event in zip(t,e))))
    assert np.array_equal(y,np.minimum(t,h)) and np.array_equal(d,e.astype(bool)&(t<=h))
    return dict(split=name,horizon=h,n=len(t),events=e.sum(),max_time=t.max(),max_event=t[e==1].max(),
                at_event=((t==h)&(e==1)).sum(),at_censor=((t==h)&(e==0)).sum(),
                above_event=((t>h)&(e==1)).sum(),above_censor=((t>h)&(e==0)).sum(),
                changed_time=(t!=y).sum(),changed_flag=(e!=d).sum(),in_window_events=d.sum())


def historic(check_inputs=None):
    config=json.loads((FORMAL/'experiment_manifest.json').read_text())
    paths=[FORMAL/f'preproc/{a}/seed_{i}.pt' for a in config['variants'] for i in config['seeds']]
    assert len(paths)==12
    ids,edges,h=extract(paths[0])
    for p in paths[1:]:
        other,g,v=extract(p)
        assert v==h and other==ids and np.array_equal(g,edges)
    src=Path(config['arguments']['train_tte'])
    assert src.read_bytes()==(ROOT/'datasets/scania/train_tte.csv').read_bytes()
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='d8c2379ed7c95a575dd869730b2b3b96d660317f49e57de300518ff3b08d53a5'
    df=pd.read_csv(src).set_index('vehicle_id',verify_integrity=True)
    all_ids=sum(ids.values(),[])
    assert sorted(all_ids)==sorted(df.index) and len(df)==23550
    training=df.loc[ids['train_vids']]
    assert h==training[TIME].max()
    q=np.percentile(training.loc[training[EVENT]==1,TIME],np.linspace(0,100,51))
    np.testing.assert_allclose(q[1:-1],edges[1:-1],rtol=0,atol=1e-9)
    # Compare all label and bin inputs, not validation/test performance.
    op=pd.read_csv(config['arguments']['train_oper'],usecols=['vehicle_id','time_step'])
    records=op.groupby('vehicle_id').time_step.agg(['size','max'])
    assert sorted(records.index)==sorted(df.index)
    if check_inputs is not None:
        check_inputs(ids,edges,h,df,op)
    result=[]
    for key,vids in ids.items():
        group=df.loc[vids].join(records)
        t,e=group[TIME].to_numpy(),group[EVENT].to_numpy()
        row=counts(key,t,e,h)
        def bins(v):return (np.searchsorted(edges,v,side='right')-1).clip(0,len(edges)-2)
        old=bins(np.minimum(t,h))
        targets=[absolute_target(dict(tte=z,repair_flag=r),edges,h) for z,r in zip(t,e)]
        y,d,new=map(np.array,zip(*targets))
        np.testing.assert_array_equal(y,t)
        np.testing.assert_array_equal(d,e)
        np.testing.assert_array_equal(old,new)
        assert (group['max']<t).all() and (group['max']<=h).all()
        row.update(last_left=edges[-2],last_edge=edges[-1],changed_bin=(old!=new).sum(),
                   after_horizon=(group['max']>h).sum(),at_or_after_outcome=(group['max']>=t).sum(),
                   last_count_diff=((e==0)&(group['size']!=t)).sum())
        result.append(row)
    return pd.DataFrame(result)


def development():
    # Raw follow-up remains available for IPCW. Only inspect training and development.
    base=HERE.parent/'landmarks'
    results=[]
    for split,files in [('train',[base/'b2/data/development.npz']+[base/f'b3/calendar/fold{i}.npz' for i in (1,2,3)]),
                        ('val',[base/'b2/data/development.npz']+[base/f'b4/shift{i}.npz' for i in (1,2,3)])]:
        for j,p in enumerate(files):
            with np.load(p) as f:
                get=lambda key:f[split+'_'+key]
                t,e=get('u'),get('event')
                row=counts(split+str(j),t,e,120.)
                time=np.expm1(get('x')[:,:,0].astype(float))
                row['after_prediction']=int(((time>get('age')[:,None]+1e-4)&get('valid')).any(1).sum())
                results.append(row)
    return pd.DataFrame(results)


if __name__=='__main__':
    for name,fn in [('historic',historic),('development',development)]:
        table=fn()
        table.to_csv(HERE/(name+'.csv'),index=False)
        print(table.to_string(index=False))
