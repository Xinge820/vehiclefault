"""Read existing S1 predictions only. No inference, training or test access."""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'b2'))
import analyze as a
storage=HERE.parents[2]/'solution'
stats=pd.read_csv(storage/'matched/summary.csv').set_index('arm')
d,_=a.load('S1')
u,e=d['val_u'],d['val_event']
w=a.weights(len(u))
table=[]
for arm in ['on','TimesNet','LSTM','off']:
    risk=[]; end=[]
    for seed in a.SEEDS:
        path=storage/f'run{seed}'/arm
        meta=json.loads((path/'verified.json').read_text())
        z=np.load(path/('V2.npz' if arm in ['on','off'] else arm+'.npz'))
        assert meta['seed']==seed and meta['epoch']==int(z['epoch'])
        np.testing.assert_array_equal(z['id'],d['val_id'])
        _,m,s=a.areas(z['S'],a.END)
        risk.append(-m)
        end.append(a.simple(1-s[:,-1],u,e))
    np.testing.assert_allclose(np.mean(end),stats.loc[arm,'C120_mean'])
    c,b,n=a.boot(risk,u,e,120,w)
    if arm=='on':
        ref=c; reps=b
        np.testing.assert_allclose(ref,.7375114915461299)
    lo,hi=np.quantile(reps-b,[.025,.975])
    table.append(dict(arm=arm,n=len(u),pairs=n,C_mean120=c,C120=np.mean(end),IBS=stats.loc[arm,'IBS_mean'],
                      SGS_minus_arm_C=ref-c,low=lo,high=hi))
frame=pd.DataFrame(table)
frame.to_csv(HERE/'comparison.csv',index=False)
print(frame.to_string(index=False))
