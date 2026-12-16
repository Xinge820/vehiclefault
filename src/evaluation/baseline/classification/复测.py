"""Replay archived classification estimators on their original held-out data."""
import argparse
import csv
import gc
import importlib.util
import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'baselines/vehicle4demo'
REF = HERE / '参考与输入'
sys.path.insert(0, str(ROOT))
HEADER = '模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致'.split(',')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def emit(row, scope, count, unit, values, refs):
    result = []
    for metric, measured in values.items():
        reference = refs.get(metric, '')
        if not np.isfinite(measured):
            raise ValueError(f'{row["模型"]}: {metric} = {measured}')
        match = '无历史值'
        if reference != '':
            reference = str(reference)
            digits = len(reference.partition('.')[2]); match = '是' if round(float(measured), digits) == float(reference) else '否'
        result.append(['基线 '+row['模型'],row['数据集'],row['种子或折'],scope,count,unit,metric,reference,format(measured,'.12g'),match])
    return result


def new_model(model,state,device):
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()


def state(row):
    return torch.load(HERE / row['归档文件'],map_location='cpu',weights_only=True)


def seq_models(entries,device):
    paths = {'aps':ROOT/'dataset/aps/scania_aps_timeseries_long.csv', 'chassis':ROOT/'dataset/chassis/brake_system_timeseries_long.csv'}
    sys.path.insert(0,str(BASE/'Chassis/baselines'))
    modules = {key:load_module(key+'_seq_baseline', path) for key,path in [('aps',BASE/'ScaniaAPS/run_baselines.py'),('chassis',BASE/'Chassis/baselines/run_baselines.py')]}
    from models import CNN1D
    comp=load_module('comparison_gru', ROOT/'experiment/run_comparison_baselines.py'); result=[]
    for tag,dataset in [('aps','模拟 APS'),('chassis','底盘')]:
        runner=modules[tag]
        _, val=runner.load_and_split(str(paths[tag]),seed=42)
        dataset_cls=runner.APSSeqDataset if tag=='aps' else runner.ChassisSeqDataset
        loader=DataLoader(dataset_cls(val),batch_size=64,shuffle=False)
        counts=len(loader.dataset)
        for row in entries:
            if row['数据集']!=dataset or '(gru' in row['模型']:continue
            arch=row['模型'].split()[0].lower()
            if tag=='aps':
                model=CNN1D(runner.INPUT_DIM,runner.NUM_CLASSES) if arch=='cnn' else runner.build_model(arch)
            else:model=runner.build_model(arch,runner.INPUT_DIM,runner.NUM_CLASSES,seq_len=runner.TOTAL_INPUT_LEN)
            model=new_model(model,state(row),device); acc,f1,_,cm=runner.evaluate(model,loader,device); assert cm.sum()==counts
            refs={}
            if 'seed42/chassis_' in row['来源']:
                text=(REF/f'seed42_{arch}.log').read_text(); acc_h,f1_h=re.findall(r'acc=([\d.]+)\s+F1-macro=([\d.]+)',text)[-1];refs={'Accuracy':acc_h,'Macro-F1':f1_h}
            result+=emit(row,'原验证序列',counts,'序列',{'Accuracy':acc,'Macro-F1':f1},refs); print(row['模型'],dataset,acc,f1,flush=True)
        del loader,val
        cache={}
        for row in entries:
            if row['数据集']!=dataset or '(gru' not in row['模型']:continue
            weights=state(row); dim=weights['gru.weight_ih_l0'].shape[1]; ver=Path(row['归档文件']).parent.name
            mode='legacy_baseline' if tag=='aps' and dim==16 else 'repo_preprocessor'
            if mode not in cache:
                args=argparse.Namespace(aps_csv=str(paths['aps']),chassis_csv=str(paths['chassis']),test_size=.2,seed=42,svm_downsample=1,aps_feature_mode=mode)
                data=comp.load_classification_task(args,tag)
                val_ds=comp.SequenceDataset(data['val_gru'],data['val_len'],data['val_y']);cache[mode]=DataLoader(val_ds,batch_size=64);del data
            vloader=cache[mode]; model=new_model(comp.GRUClassifier(dim,runner.NUM_CLASSES,128,2,.2,'gru.weight_ih_l0_reverse' in weights),weights,device)
            values=comp.evaluate_classifier(model,vloader,device)
            refs={x['metric']:x['baseline'] for x in read_csv(REF/f'{tag}_{ver}.csv')}
            result+=emit(row,'原验证序列',len(vloader.dataset),'序列',values,refs);print(row['模型'],dataset,values,flush=True)
    return result


def component(entries,device):
    comp=load_module('componentx',ROOT/'experiment/run_scania_componentx_baselines.py'); prep=comp.scania_prep.ScaniaTransformerPreprocessor();data_dir=ROOT/'dataset/scania'
    # fit() uses only vehicle, time, counter columns and training specifications.
    use=[comp.scania_prep.VID_COL,comp.scania_prep.TIME_COL,*comp.scania_prep.COUNTER_COLS];types={c:('int32' if c==comp.scania_prep.VID_COL else 'float32') for c in use}
    train=pd.read_csv(data_dir/'train_operational_readouts.csv',usecols=use,dtype=types); prep.fit(train,comp.read_spec_csv(data_dir/'train_specifications.csv'));del train
    result=[]
    for split in ('validation','test'):
        labels=comp.read_eval_labels(data_dir/f'{split}_labels.csv',None)
        records=comp.load_split(split,str(data_dir/f'{split}_operational_readouts.csv'),str(data_dir/f'{split}_specifications.csv'),labels,prep,None,'val')
        # Convert final windows per batch rather than allocating an extra full split.
        def collate(recs):
            x,n,y=comp.vehicle_records_to_arrays(recs,prep.total_input_len);return torch.from_numpy(x),torch.from_numpy(n),torch.from_numpy(y)
        loader=DataLoader(records,batch_size=64,collate_fn=collate)
        for row in entries:
            if row['数据集']!='Scania Component X':continue
            path=Path(row['归档文件']);arch=row['模型'].split()[0];w=state(row)
            model=new_model(comp.RNNClassifier(arch.lower(),w['rnn.weight_ih_l0'].shape[1],5,128,2,.2,'rnn.weight_ih_l0_reverse' in w),w,device)
            values=comp.evaluate_rnn(model,loader,device);ref={x['指标']:x['基线结果'] for x in read_csv(REF/f'componentx_{path.parent.name}.csv') if x['对比模型']==arch and split in x['评估口径']}
            result+=emit(row,f'官方 {split} 最后窗口',len(records),'辆车',values,ref);print(row['模型'],split,values,flush=True)
        del loader,records;gc.collect()
    return result


def original_metrics(reference, values, integer=()):
    # Original reports round supervised metrics to four decimals, including 1.0000.
    return {key:(str(int(float(reference[key]))) if key in integer else f'{float(reference[key]):.4f}') for key in values}


def binary_values(y,p,t):
    pred=(p>=t).astype(int);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Total_Cost=int(10*fp+500*fn),FP=int(fp),FN=int(fn),TP=int(tp),TN=int(tn),
                Recall=recall_score(y,pred),Precision=precision_score(y,pred,zero_division=0),
                F1=f1_score(y,pred),ROC_AUC=roc_auc_score(y,p),Accuracy=accuracy_score(y,pred))


def tabular(entries,device):
    result=[]
    for tag,ds in [('engine','EngineFaultDB'),('uci_aps','UCI APS'),('vibration','底盘振动')]:
        if tag=='vibration':
            frame=pd.read_csv(BASE/'Chassis/dataset/chassis/chassis_vibration/vibration.csv'); y=frame.pop('class').to_numpy()
            _,x,_,y=train_test_split(frame.to_numpy(),y,test_size=.2,random_state=42,stratify=y)
        else:
            frame=pd.read_csv(REF/f'{tag}_test.csv');label='Fault' if tag=='engine' else 'class'
            y=frame.pop(label).to_numpy();x=frame.to_numpy()
            history={r['Model']:r for r in read_csv(REF/f'{tag}_metrics.csv')}
            if tag=='uci_aps':
                val=pd.read_csv(REF/'uci_aps_val.csv');vy=val.pop(label).to_numpy();vx=val.to_numpy()
        for row in entries:
            if row['数据集']!=ds or not row['归档文件'].endswith('.pkl'):continue
            name=row['模型'];clf=joblib.load(HERE/row['归档文件']);assert clf.n_features_in_==x.shape[1]
            if hasattr(clf,'n_jobs'):clf.n_jobs=2
            if tag=='vibration':
                pred=clf.predict(x);vals={'Accuracy':accuracy_score(y,pred),'Macro-F1':f1_score(y,pred,average='macro')};result+=emit(row,'原分层测试窗口',len(y),'窗口',vals,{})
            elif tag=='engine':
                pred=clf.predict(x); prob=clf.predict_proba(x); classes=clf.classes_; vals=dict(Accuracy=accuracy_score(y,pred),Macro_F1=f1_score(y,pred,average='macro'),Weighted_F1=f1_score(y,pred,average='weighted'),Macro_Precision=precision_score(y,pred,average='macro'),Macro_Recall=recall_score(y,pred,average='macro'),Cohens_Kappa=cohen_kappa_score(y,pred),ROC_AUC_OvR=roc_auc_score(y,prob,multi_class='ovr',average='macro'))
                vals.update(zip(('F1_Normal','F1_Fault1','F1_Fault2','F1_Fault3'),f1_score(y,pred,labels=classes,average=None)))
                result+=emit(row,'原分层测试记录',len(y),'条记录',vals,original_metrics(history[name],vals))
            else:
                h=history[name];t=float(h['Opt_Threshold']);prob=clf.predict_proba(x)[:,1]; vprob=clf.predict_proba(vx)[:,1]
                for where,target,yp,threshold,keys,prefix in [
                        ('原验证集/历史最优阈值',vy,vprob,t,('Total_Cost','FP','FN','Recall'),'Val'),
                        ('官方测试集/历史最优阈值',y,prob,t,('Total_Cost','FP','FN','TP','TN','Recall','Precision','F1','ROC_AUC','Accuracy'),'Test'),
                        ('官方测试集/阈值0.5',y,prob,.5,('Total_Cost','FP','FN','Recall'),'Default')]:
                    all_values=binary_values(target,yp,threshold);vals={k:all_values[k] for k in keys}
                    if prefix=='Val': refs={k:h['Val_'+('Cost' if k=='Total_Cost' else k)+'_Opt'] for k in keys}
                    elif prefix=='Default': refs={k:h['Test_'+k+'_50'] for k in keys}
                    else:refs={k:h['Test_'+k] for k in keys}
                    result+=emit(row,where,len(target),'条记录',vals,original_metrics(refs,vals,('Total_Cost','FP','FN','TP','TN')))
            print(ds,name,vals,flush=True)
    return result


GROUPS={'component':component,'sequence':seq_models,'tabular':tabular}


def combine():
    rows=[]
    for group in GROUPS:
        rows.extend(json.loads((HERE/f'{group}.json').read_text()))
    p=HERE/'指标.csv';tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(HEADER);writer.writerows(rows)
    tmp.replace(p)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--group',choices=[*GROUPS,'all','merge'],default='all');ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');args=ap.parse_args()
    entries=[r for r in read_csv(HERE/'清单.csv') if r['归档文件']]
    for group,method in GROUPS.items():
        if args.group in ('all',group):
            data=method(entries,args.device);dest=HERE/f'{group}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest)
    if args.group in ('all','merge'):combine()
