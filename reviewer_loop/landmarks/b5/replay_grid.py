"""Freeze the selected epoch and replay every prespecified development schedule."""
from rotate_center import (HERE,ROOTS,SEEDS,DUAL,folder,checkpoint,record,load,
                           b,torch,np,argparse,hashlib,json,sys)
import pandas as pd
sys.path.insert(0,str(DUAL/'confirmation'))
from verify import SCHEDULES,data_for,a

@torch.no_grad()
def replay(arms,seeds):
    datasets={key:data_for(key) for key in SCHEDULES}
    batches={k:b.base.cohort(d,'val','V2') for k,d in datasets.items()}
    net=b.model(202,10)
    rows=[]
    for seed in seeds:
        for arm in arms:
            root=folder(arm,seed)
            ck=checkpoint(root)
            meta=record(root)
            assert meta['epoch']==ck['epoch'] and ck['seed']==seed and ck['width']==202
            assert meta['replay_max']<1e-6
            np.testing.assert_array_equal(ck['edges'],a.END)
            load(net,ck)
            if arm in ('Combined','Phase'):
                parent=checkpoint(folder('Local' if arm=='Combined' else 'PhaseLocal',seed))
                assert all(torch.equal(x,parent['state'][k]) for k,x in ck['state'].items())
                torch.testing.assert_close(ck['offset'],parent['offset']+meta['shift'],rtol=0,atol=0)
            with np.load(root/'val.npz') as ref:
                for key in SCHEDULES:
                    d=datasets[key]
                    S,r,t=b.evaluate(net,batches[key],ck['offset'].cuda())
                    dest=HERE/'predictions'/arm/f'run{seed}'
                    dest.mkdir(parents=True,exist_ok=True)
                    f=dest/f'{key}.npz'
                    if key=='plan':
                        np.testing.assert_array_equal(ref['age'],d['val_age'])
                        np.testing.assert_array_equal(ref['id'],d['val_id'])
                        np.testing.assert_array_equal(ref['teacher'],t)
                        np.testing.assert_array_equal(ref['router'],r)
                        np.testing.assert_allclose(ref['S'],S,atol=1e-6,rtol=1e-6)
                    if f.exists():
                        with np.load(f) as old:
                            np.testing.assert_array_equal(old['id'],d['val_id'])
                            np.testing.assert_allclose(old['S'],S,rtol=1e-6,atol=1e-6)
                    else:
                        np.savez(f,S=S,id=d['val_id'],age=d['val_age'],router=r,teacher=t)
                    if arm!='B2':
                        with np.load(HERE/'predictions'/'B2'/f'run{seed}'/f'{key}.npz') as base:
                            np.testing.assert_array_equal(base['teacher'],t)
                    rows.append(dict(arm=arm,seed=seed,epoch=ck['epoch'],schedule=key,n=len(S),
                                  max_abs_diff=float(abs(S-ref['S']).max()) if key=='plan' else np.nan))
            print('PASS',arm,seed,len(SCHEDULES),'schedules',flush=True)
    pd.DataFrame(rows).to_csv(HERE/('replay_phase.csv' if 'Phase' in arms else 'replay.csv'),index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=list(ROOTS),default=['B2','B3','Local','Combined'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=p.parse_args()
    replay(args.arms,args.seeds)
