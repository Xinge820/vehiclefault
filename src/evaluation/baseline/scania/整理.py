"""Merge independently replayed Scania baseline releases and provenance into two CSVs."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import os
from common import HERE, HEADER, MANIFEST, rows_to
LIB=Path(os.environ["HISTORICAL_TIMESERIES_ROOT"])
DEMO=Path(os.environ["HISTORICAL_DEMO_ROOT"])
SOURCE=Path(os.environ["HISTORICAL_FAILREDETECT_ROOT"])

GROUPS=('classical/legacy','classical/snapshot','dynamic_tf')

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()

def readcsv(p,header):
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f)
        if next(r)!=header:raise ValueError(p)
        return list(r)

def source_for(p):
    name=p.name
    if 'fair' in p.parts:
        return SOURCE/'checkpoints'/name
    if 'upstream' in p.parts:
        return LIB/'checkpoints'/p.relative_to(HERE/'weights/upstream')
    if '__' in name:
        folder,name=name.split('__')
        return LIB/'checkpoints'/folder/name
    proposed=DEMO/'models/proposed'/name
    if proposed.exists() and proposed.samefile(p):return proposed
    if '_seed' in name:return LIB/'checkpoints/multiseed'/name
    return LIB/'checkpoints'/name

def local_releases(digests):
    files={}
    refs=json.loads((HERE/'表8时序.json').read_text())['models']
    table={item['checkpoint']:(name,seed,item) for name,v in refs.items() for seed,item in v['seeds'].items() if item['checkpoint']}
    fair_parts=readcsv(HERE/'parts/fair.csv',HEADER)
    for p in sorted((HERE/'weights').rglob('*.pt')):
        if 'preproc' in p.name:continue
        rel=p.relative_to(HERE).as_posix()
        sha=digests[rel];src=source_for(p)
        if not src.is_file():raise FileNotFoundError(src)
        if sha in files:
            files[sha][6]+=' | '+str(src)
            continue
        stem=p.stem
        if 'fair' in p.parts:
            seed=42 if 'seed' not in stem else int(stem.rsplit('seed',1)[1])
            name='DeepHit (fair)';parts=[row for row in fair_parts if row[2]==str(seed)]
            assert len(parts)==22
            method='原 torchtuples 验证损失早停';note='独立验证与随访测试，均使用配套预处理器内的车辆清单。'
        else:
            name=stem
            if stem.endswith('_baseline_update') and '__' not in stem:name=p.parent.name+'__'+stem
            standard=HERE/'parts'/(name+'.csv')
            old=HERE/'parts'/(name+'_upstream.csv')
            if p.parent.name=='upstream' and old.exists():standard=old;name+='_upstream'
            parts=readcsv(standard,HEADER)
            seed=parts[0][2]
            method='历史内部验证 C-index 最高轮次'
            if '303步' in parts[0][3]:
                method='原件名 survival_best；缺训练选模日志'
            note=parts[0][3]
            if name=='scania_best_upstream':name='iTransformer（旧 scania_best）'
            elif 'upstream' in name:name+='（历史版本）'
            else:name+='（时序生存）'
        if rel in table:
            family,label,item=table[rel]
            name+=f'；表8 {family}'
            note+=f'；训练记录标签{label}，实际验证划分{item["actual_split_seed"]}。五项同次最佳日志核验见表8时序.json。'
            if str(seed)!=str(label):seed=f'{label}（实际划分{item["actual_split_seed"]}）'
        if p.stem=='scania_patchtst_seed42':
            note+='；与 scania_patchtst_survival_bins50_42 的张量相同，导出字节不同。'
        agreements=sum(row[-1]=='是' for row in parts); available=sum(row[-1]!='无历史值' for row in parts)
        note+=f'；原评估记录 {agreements}/{available} 项在所示精度一致。' if available else '；缺可核对的同次历史数值。'
        files[sha]=['Scania','生存分析',name,seed,'已加载全量复测',method,str(src),rel,sha,note]
    return list(files.values())

def unavailable():
    r=[]
    def add(name,seed,src,note):
        r.append(['Scania','生存分析',name,seed,'缺少独立模型原件','见原始记录',str(src),'','',note])
    add('GRU（表8）',1,LIB/'gru_surv_scania_bins50_1.log','同目录写入了划分2的模型和分箱；划分1有历史日志，未找到独立权重。')
    add('离散时间 SVM（50箱）',42,LIB/'checkpoints/scania_svm_bins50','scania_svm_discrete_survival_baseline.joblib 未找到，历史日志止于 Start training。')
    add('Dynamic DeepHit（PyTorch aggressive）','未核实',LIB/'ddh4scania.sh','脚本指定 scania_ddh_aggressive.pt；未找到对应检查点。')
    for folder in ('comparison_scania_componentx_survival_full','comparison_scania_componentx_survival_eval4downstream_full'):
        p=SOURCE/'result'/folder/'metrics.json'
        for x in json.loads(p.read_text())['results']:
            add(x['model']+'（'+folder+'）',42,p,'历史对照实验保存汇总指标，未发现本批独立模型文件。')
    p=SOURCE/'result/classical_survival_baselines_fair/per_seed_metrics.csv'
    with p.open() as f:
        models=sorted({x['model'] for x in csv.DictReader(f)})
    for model in models:
        add(model+'（fair snapshot）','42,1,2',p,'该批原训练代码只导出评价指标。与已归档经典205/213维模型分别登记。')
    original=Path('/mnt/d/vehiclefault_v2-main/baseline')
    r.append(['Scania','分类','LightGBM（五分类）','5折，42','缺少独立模型原件','GridSearchCV 自定义误分类代价，5折搜索后 refit',
              str(original/'Vehicle_fault_detection_lgbm.ipynb'),'','','笔记本保留保存成功的输出和 joblib.dump 调用；项目目录、14个ZIP及1个7z内未找到 lgbm_scania_model.pkl。'])
    r.append(['Scania','分类','RFormer','未核实','缺少独立模型原件','工具函数在验证损失最优时允许保存',
              str(original/'RFormer/src/scania/utils.py'),'','','源代码第109–113行写入 best_v_loss.pth.tar，未核实具体训练调用。项目目录及归档中未找到原件。'])
    return r

def build():
    artifacts=[f for root in ('weights','reference','source') for f in (HERE/root).rglob('*') if f.is_file() and '__pycache__' not in f.parts]
    digests={f.relative_to(HERE).as_posix():digest(f) for f in artifacts}
    files=local_releases(digests)+unavailable()
    metrics=[]
    for part in sorted((HERE/'parts').glob('*.csv')):
        group=readcsv(part,HEADER)
        if part.name not in ('fair.csv','表8复测.csv'):
            for row in group:
                if row[3]=='原选模内部验证':row[3]='内部验证，含尾部公式（当前源码）'
        metrics.extend(group)
    for group in GROUPS:
        d=HERE/group
        for row in readcsv(d/'files.csv',MANIFEST):
            if row[7] and not row[7].startswith(group+'/'):row[7]=group+'/'+row[7]
            if row[7] and not (HERE/row[7]).is_file():raise FileNotFoundError(row[7])
            files.append(row)
        metrics.extend(readcsv(d/'metrics.csv',HEADER))
        for line in (d/'SHA256SUMS').read_text().splitlines():
            sha,filename=line.split(maxsplit=1)
            digests[group+'/'+filename.lstrip('*')]=sha
    for row in files:
        if row[7]:assert digests[row[7]]==row[8],row
    rows_to(HERE/'清单.csv',MANIFEST,files);rows_to(HERE/'指标.csv',HEADER,metrics)
    dst=HERE/'SHA256SUMS'
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(''.join(f'{h}  {p}\n' for p,h in sorted(digests.items())))
    tmp.replace(dst)
    print(f'{len(files)} entries, {sum(bool(x[7]) for x in files)} checkpoints, {len(metrics)} evaluated metrics')
if __name__=='__main__':build()
