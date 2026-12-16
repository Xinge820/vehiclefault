"""Score the archived or selected-run Table 8 checkpoints without updating their files."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import math
import subprocess
import sys

PROJECT = Path(os.environ['PROJECT_ROOT']).resolve()
ARCHIVE = Path(os.environ['ARCHIVE_ROOT']).resolve()
WEIGHTS = Path(os.environ['WEIGHTS_DIR']).resolve()
OUT = Path(os.environ['RUN_DIR'])/'scania'
BASE = ARCHIVE/'baseline/scania'
SNAP = BASE/'classical/snapshot'
DEVICE = os.getenv('DEVICE', 'cuda')
SEEDS = (42,1,2)
TEMPORAL = ('TimesNet','PatchTST','iTransformer','LSTM','GRU')
CLASSICAL = ('CPH','SSVM','GBSA','RSF')
MODEL = '提出方法'
MODELS = (MODEL,*TEMPORAL,*CLASSICAL)
KEYS = {'C-index':'c_index','IBS':'ibs','TD-AUC':'td_auc','RMSE':'rmse','MAE':'mae'}
FIELDS = ['model','metric','value','scope','seed','comparison_group','split_seed','samples','target','evaluator','checkpoint']


def load_module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory():
    temporal_manifest = BASE/'表8时序.json'
    temporal = (json.loads(temporal_manifest.read_text())['models']
                if WEIGHTS == ARCHIVE and temporal_manifest.is_file() else None)
    packaged = PROJECT.parent/'checkpoints/08_scania'
    rows, missing = [], []
    for model in MODELS:
        seeds = (42,) if model == MODEL and WEIGHTS == ARCHIVE else SEEDS
        for seed in seeds:
            source = WEIGHTS/'scania'
            if WEIGHTS != ARCHIVE:
                marker = source/model/f'seed{seed}/completed.json'
                if not marker.is_file():
                    missing.append((model,seed,'本次训练尚无完成记录'))
                    continue
                entry = json.loads(marker.read_text())
                if (entry['model'],entry['seed']) != (model,seed):
                    raise ValueError(marker)
                path = WEIGHTS/entry['checkpoint']
                prep = WEIGHTS/entry['preprocessor'] if entry['preprocessor'] else None
                split, evaluator = entry['split_seed'], entry['evaluator']
            elif model == MODEL:
                path = source/f'seed{seed}/scania_seed{seed}.pt'
                prep = path.parent/f'preproc_scania_seed{seed}.pt'
                split,evaluator = 42,None
            elif model in TEMPORAL:
                prep = BASE/'weights/sequence/preprocess_scania_baselines_seed42.pt'
                if temporal is None:
                    # Packaged seed42 checkpoints have a known split and historical readout.
                    paths = list((packaged/model/'seed42').glob('*.pt'))
                    if seed != 42 or len(paths) != 1:
                        continue
                    path,split = paths[0],42
                    evaluator = 'conditional' if model == 'LSTM' else 'tail'
                else:
                    record = temporal[model]['seeds'][str(seed)]
                    if not record.get('checkpoint'):
                        continue
                    path = BASE/record['checkpoint']
                    split,evaluator = record['actual_split_seed'],record['evaluator']
            else:
                paths = list((packaged/model/f'seed{seed}').glob('*'))
                paths = [p for p in paths if p.is_file() and p.suffix in ('','.gbsa','.coxph')]
                if len(paths) != 1:
                    continue
                path,prep,split,evaluator = paths[0],None,seed,None
            absent = [str(p) for p in (path,prep) if p is not None and not p.is_file()]
            if absent:
                missing.append((model,seed,'文件缺失 '+', '.join(absent)))
                continue
            rows.append(dict(model=model,seed=seed,path=path,prep=prep,split=split,evaluator=evaluator))
    return rows,missing


def write(path,header,rows):
    dst=path.with_suffix('.tmp')
    with dst.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
    dst.replace(path)


def check_sources():
    lib=PROJECT/'baselines/scania'
    for path in [ARCHIVE/'scania/seed42/downstream.py',PROJECT/'eval4downstream.py',
                 PROJECT/'BAAI__bge-m3_hf/pytorch_model.bin',BASE/'table_runs.py',
                 SNAP/'快照.py',SNAP/'复测.py',
                 lib/'models/TimesNet.py',lib/'models/iTransformer.py',lib/'models/PatchTST.py']:
        if not path.is_file(): raise FileNotFoundError(path)


def check_imports(group):
    if group=='main':
        load_module('table8_downstream',ARCHIVE/'scania/seed42/downstream.py')
    elif group=='classical':
        sys.path.insert(0,str(SNAP))
        load_module('table8_snapshot',SNAP/'复测.py')
    else:
        sys.path.insert(0,str(BASE))
        import table_runs
        import scania_paper_temporal


def main():
    if len(sys.argv)==1:
        print("历史表 8 原口径复现。返修版 RMST120 统一比较请运行 python reviewer_loop/landmarks/b8/report8.py --extra")
    if len(sys.argv)==3 and sys.argv[1]=='imports':
        check_imports(sys.argv[2])
        return
    check_sources()
    rows,_=inventory()
    for name in ('train_operational_readouts.csv','train_specifications.csv','train_tte.csv'):
        if not (PROJECT/'dataset/scania'/name).is_file(): raise FileNotFoundError(name)
    available = {(r['model'],r['seed']):r for r in rows}
    order = ('TimesNet', 'PatchTST', 'iTransformer', 'RSF', 'SSVM', 'GBSA', 'CPH', 'LSTM', 'GRU', MODEL)
    selected = {}
    for model in order:
        for seed in SEEDS:
            if (model, seed) in available:
                selected[model] = available[model, seed]
                break
        else:
            raise RuntimeError(f"{model} 缺少可用权重")
    if os.environ.get('CHECK_ONLY')=='1':
        for group in ('main','temporal','classical'):
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'imports',group],check=True)
        print('Scania 表8原实验评估：' + '，'.join(f"{model} seed{e['seed']}" for model,e in selected.items()))
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        score_family(sys.argv[1],selected)
        return
    details = []
    for step,(family,label) in enumerate((('main','主模型'),('temporal','时序基线'),('classical','经典生存基线')),1):
        print(f"\n[{step}/4] 评估{label}",flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),family],check=True)
        with (OUT/f'{family}.csv').open(encoding='utf-8-sig',newline='') as f:
            details.extend(csv.DictReader(f))
    print("\n[4/4] 汇总单种子实测指标",flush=True)
    write(OUT/'metrics.csv',FIELDS,[[row[k] for k in FIELDS] for row in details])
    table = []
    for model in order:
        group = {r['metric']:float(r['value']) for r in details if r['model']==model}
        expected = set(KEYS)-({'IBS'} if model in CLASSICAL else set())
        if set(group)!=expected or not all(math.isfinite(v) for v in group.values()):
            raise ValueError(f"{model} 指标不完整或无效")
        table.append([model,*[format(group[k],'.2f' if k in ('RMSE','MAE') else '.4f') if k in group else '—' for k in KEYS]])
    write(OUT/'表8.csv',['模型',*KEYS],table)


def proposed(entries):
    from torch.utils.data import DataLoader
    d = load_module('table8_downstream',ARCHIVE/'scania/seed42/downstream.py')
    d.ROOT,d.DATA = PROJECT,PROJECT/'dataset/scania'
    for e in entries:
        d.HERE = e['path'].parent
        d.evaluation.set_seed(e['seed'])
        prep,edges = d.load_preprocessor(e['seed'])
        vehicles = d.vehicles('train',prep,e['split'])
        ds = d.evaluation.ScaniaInternalSurvDataset(vehicles,prep.label_horizon,prep,0.,edges)
        del vehicles
        loader = DataLoader(ds,batch_size=64,shuffle=False,collate_fn=d.evaluation.collate_internal_surv)
        net = d.load_model(DEVICE,e['seed'])
        raw = d.evaluation.predict_and_eval(net,loader,DEVICE,edges,is_internal=True)
        values = {k:raw[{'RMSE':'rul_rmse_A','MAE':'rul_mae_A'}.get(k,v)] for k,v in KEYS.items()}
        yield e,values,len(ds),sum(int(v[3]) for v in ds)


def score_family(family,selected):
    if family=='main':
        scores = proposed([selected[MODEL]])
        scope,target = '内部验证/车辆末次读数','RUL'
    elif family=='temporal':
        from scania_paper_temporal import score
        scores = score([selected[n] for n in TEMPORAL], PROJECT, ARCHIVE, DEVICE, WEIGHTS==ARCHIVE)
        scope,target = '内部验证/时序末次读数','TTE'
    elif family=='classical':
        from scania_paper_classical import score
        scores = score([selected[n] for n in CLASSICAL], PROJECT, ARCHIVE)
        scope,target = '内部验证/205维随机快照','RUL'
    else:
        raise ValueError(family)
    rows = []
    for e,values,n,events in scores:
        method = e['evaluator'] if family=='temporal' else ('公式A' if family=='main' else '随机快照')
        for k,v in values.items():
            error = k in ('RMSE','MAE')
            rows.append([e['model'],k,v,scope,e['seed'],'',e['split'],events if error else n,
                         target if error else '生存风险',method,str(e['path'])])
    write(OUT/f'{family}.csv',FIELDS,rows)


if __name__=='__main__':
    main()
