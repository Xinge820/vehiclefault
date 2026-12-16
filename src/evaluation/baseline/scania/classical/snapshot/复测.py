"""Re-evaluate the saved 205-feature random-snapshot Scania models without fitting weights."""
import argparse
import csv
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
from 快照 import snapshots
from torch.utils.data import DataLoader

CONFIG={
 'CPH':('coxph_scania.coxph',1,None),
 'GBSA':('gbsa_scania.gbsa',2,'gbsa_scania_2.log'),
 'SSVM':('ssvm_model_best',2,'ssvm_best_2.log'),
 'RSF':('rsf_model_tuned_v1',42,'rsf_tuned_v1_2.log'),
 'DeepHit':('deephit_model_best',42,'deephit_best.log'),
 'SurvTRACE':('survtrace_model_best',42,'survtrace_best.log')}
HEADER='模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致'.split(',')


def references(path):
    data={};stage='随机快照'
    for line in path.read_text(errors='replace').splitlines():
        if 'TTE-aligned (last snapshot)' in line:stage='最后快照'
        m=re.match(r'\s*> (C-index(?: \(vs TTE\))?|(?:TTE )?RMSE|(?:TTE )?MAE|IBS|TD-AUC|Conc-td):\s*([\d.]+)',line)
        if m:
            key=m[1].replace(' (vs TTE)','').replace('TTE ','');data[(stage,key)]=m[2]
    return data


def cindex(risk,time,event,flip=.3):
    risk=np.asarray(risk,dtype='d');assert np.isfinite(risk).all() and np.ptp(risk)>0
    c=concordance_index_censored(event.astype(bool),time,risk)[0]
    if c < flip:risk=-risk;c=concordance_index_censored(event.astype(bool),time,risk)[0]
    return risk,c


def baseline_curve(time, event, trainrisk, risk, grid):
    order=np.argsort(time);t=time[order];e=event[order];peak=trainrisk.max()
    ex=np.exp(trainrisk[order]-peak);s=np.cumsum(ex[::-1])[::-1];h0=np.cumsum(e/np.maximum(s,1e-8));h=np.interp(grid,t,h0,left=0.,right=h0[-1]);return np.exp(-np.outer(np.exp(risk-peak),h))


def regression(truth,pred,event):
    take=event.astype(bool);return {'RMSE':float(np.sqrt(mean_squared_error(truth[take],pred[take]))),'MAE':float(mean_absolute_error(truth[take],pred[take]))}


def rsf_endpoint(forest,x):
    m=forest.model_;m.n_jobs=1
    # A terminal-node value is [time, (cumulative hazard, survival)]. Only the last time is needed.
    idx=np.searchsorted(m.unique_times_,forest.event_times_[-1],side='right')-1
    risk=np.empty(len(x));
    for start in range(0,len(x),512):
        batch=x[start:start+512]; curve=np.zeros(len(batch))
        for tree in m.estimators_:
            leaf=tree.apply(batch);curve+=tree.tree_.value[leaf,idx,1]
        risk[start:start+len(batch)]=1-curve/len(m.estimators_)
    np.testing.assert_allclose(risk[:8],forest.predict_risk(x[:8]),rtol=0,atol=1e-12)
    return risk


def classical(name,ckpt,seed,tr,v):
    model=joblib.load(ckpt)
    if name=='CPH':
        scaler,model=model['scaler'],model['model']; np.testing.assert_allclose(tr['x'].mean(0,dtype='d'),scaler.mean_,atol=1e-12);np.testing.assert_allclose(tr['x'].var(0,dtype='d'),scaler.var_,atol=1e-11)
    else:assert model.random_state==seed
    # The original script iterates the last-snapshot loader first, then shuffles training rows.
    torch.manual_seed(seed);next(iter(DataLoader(range(len(v['x'])),batch_size=2048)))
    perm=np.concatenate([b.numpy() for b in DataLoader(range(len(tr['x'])),batch_size=2048,shuffle=True)])
    xtr,t,e=tr['x'][perm],tr['t'][perm],tr['e'][perm]
    predict=model.predict_risk if name!='CPH' else model.predict
    if name=='RSF':predict=lambda x:rsf_endpoint(model,x)
    if name!='CPH':trainrisk,_=cindex(predict(xtr),t,e)
    out={}
    for stage,x,y,upper in [('随机快照',v['x'],v['t'],v['t'].max()),('最后快照',v['xlast'],v['total'],t.max())]:
        if name=='CPH':x=scaler.transform(x)
        risk,c=cindex(predict(x),y,v['e']);grid=np.linspace(0,upper,100)
        if name=='CPH': S=np.stack([fn(grid) for fn in model.predict_survival_function(x)])
        else:S=baseline_curve(t,e,trainrisk,risk,grid)
        pred=np.trapz(S,grid,axis=1)
        if stage=='最后快照':pred=v['last']+pred
        metrics={'C-index':c,**regression(y,pred,v['e'])}
        if stage=='随机快照':
            times=grid[np.linspace(5,95,20,dtype=int)];aucs,_=cumulative_dynamic_auc(Surv.from_arrays(e.astype(bool),t),Surv.from_arrays(v['e'].astype(bool),y),risk,times); metrics['TD-AUC']=float(np.nanmean(aucs))
        out[stage]=metrics
    return out


def neural(name,ckpt,tr,v):
    import torchtuples as tt
    from pycox.models import DeepHitSingle,PCHazard
    from pycox.evaluation import EvalSurv
    import scipy.integrate as integ
    # pycox 0.3 calls simps(y, x); SciPy 1.15 has simpson(y, *, x=x).
    if 'x' in __import__('inspect').signature(integ.simpson).parameters:
        integ.simps=lambda y,x:integ.simpson(y,x=x)
    if name=='DeepHit':
        lab=DeepHitSingle.label_transform(100);lab.fit(tr['t'].astype('d'),tr['e'].astype('d'));grid=lab.cuts
        net=tt.practical.MLPVanilla(205,[256]*3,100,batch_norm=True,dropout=.3)
        net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True);model=DeepHitSingle(net,duration_index=grid,device='cpu')
        s=model.predict_surv_df(v['x']).values.T
    else:
        from survtrace.config import STConfig
        from survtrace.model import SurvTraceSingle
        from sklearn.utils import Bunch
        lab=PCHazard.label_transform(100);lab.fit(tr['t'].astype('d'),tr['e'].astype('d'));grid=lab.cuts
        config=Bunch(**STConfig);config.update(dict(num_numerical_feature=205,num_categorical_feature=0,num_feature=205,vocab_size=1,out_feature=len(grid),duration_index=grid.tolist(),hidden_size=64,num_hidden_layers=3,num_attention_heads=4,intermediate_size=128,hidden_act='gelu',hidden_dropout_prob=.1,attention_probs_dropout_prob=.1,output_attentions=False,output_hidden_states=False))
        model=SurvTraceSingle(config);model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
        s=model.predict_surv(torch.from_numpy(v['x']),batch_size=16).cpu().numpy()[:,1:]
    s=np.clip(s.astype('d'),1e-7,1-1e-7);t=v['t'].astype('d');e=v['e'].astype('d');grid=grid.astype('d');risk,c=cindex(1-s[:,-1],t,e,flip=.5)
    ev=EvalSurv(pd.DataFrame(s.T,index=grid),t,e,censor_surv='km');evtime=np.linspace(grid[0],np.percentile(t,95),50);evtime=evtime[(evtime>=grid[0])&(evtime<=grid[-1])];
    measures={'C-index':c,**regression(t,np.trapz(s,grid,axis=1),e),'IBS':float(ev.integrated_brier_score(evtime)),'Conc-td':float(ev.concordance_td())};return {'随机快照':measures}


def run(cache,name):
    fname,seed,log=CONFIG[name];tr=np.load(cache/f'{seed}_train.npz');v=np.load(cache/f'{seed}_val.npz');path=HERE/'weights'/fname
    measures=neural(name,path,tr,v) if name in ('DeepHit','SurvTRACE') else classical(name,path,seed,tr,v)
    ref=references(HERE/'reference'/log) if log else {};rows=[]
    for stage,values in measures.items():
        for m,value in values.items():
            historical=ref.get((stage,m),'');same='无历史值' if not historical else ('是' if format(value,'.'+str(len(historical.partition('.')[2]))+'f')==historical else '否'); n=int(v['e'].sum()) if m in ('RMSE','MAE') else len(v['x']);metric=(('RUL ' if stage=='随机快照' else 'TTE ')+m) if m in ('RMSE','MAE') else m
            rows.append(['基线 '+name+'（205维快照）','Scania',seed,'内部验证/'+stage,n,'辆车',metric,historical,format(value,'.12g'),same])
    dest=HERE/f'{name}.csv';tmp=dest.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(HEADER);w.writerows(rows)
    tmp.replace(dest);print(name,seed,measures,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('cache',type=Path);ap.add_argument('models',nargs='+',choices=CONFIG);a=ap.parse_args()
    for name in a.models:run(a.cache,name)
