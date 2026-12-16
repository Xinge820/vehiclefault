"""Rebuild or replay the DS02 XGBoost model using the archived ML training code."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(PROJECT / 'baselines/ncmapss'))
from exp import run_cmapss_ml as original

H5 = PROJECT / 'assets/dataset/N_CMAPSS/N-CMAPSS_DS02-006.h5'
SPLITS = {'训练': [2, 5, 10, 16], '验证': [18, 20], '测试': [11, 14, 15]}
REF = {'RMSE': '9.88', 'NASA(sum)': '20525'}
WEIGHT = HERE / 'xgboost_ds02_seed42.ubj'
HEADER = '模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致'.split(',')
FILES = '数据集,任务,模型,种子或折,状态,选模依据,来源,归档文件,SHA256,说明'.split(',')
NAME = 'XGBoost（原程序重新训练）'


def write_csv(name, header, rows):
    path = HERE / name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(header); writer.writerows(rows)
    tmp.replace(path)


def merge_tables():
    for report, header in [('files', FILES), ('metrics', HEADER)]:
        rows = []
        for prefix in ('xgb', 'rf'):
            part = HERE / f'{prefix}_{report}.csv'
            if part.is_file():
                with part.open(encoding='utf-8-sig', newline='') as f:
                    reader = csv.reader(f)
                    if next(reader) != header: raise ValueError(f'Invalid schema: {part}')
                    rows.extend(reader)
        write_csv(f'{report}.csv', header, rows)
    with (HERE / 'files.csv').open(encoding='utf-8-sig', newline='') as f:
        lines = [f"{r['SHA256']}  {r['归档文件']}\n" for r in csv.DictReader(f) if r['归档文件']]
    (HERE / 'SHA256SUMS').write_text(''.join(lines))


def load_sequences(cache):
    if cache:
        if not (cache / 'READY').exists(): raise ValueError('Preprocessing cache is incomplete')
        units = [u for group in SPLITS.values() for u in group]
        return ({u: np.load(cache/f'x{u}.npy',mmap_mode='r') for u in units},
                {u: np.load(cache/f'y{u}.npy',mmap_mode='r') for u in units})
    df, _, x, y, cycles, normalizer, scaler = original.preprocess_pipeline(str(H5), train_units=original.TRAIN_UNITS)
    del df, cycles, normalizer, scaler
    gc.collect()
    return x,y


def build_matrices(cache, train):
    x,y = load_sequences(cache)
    result = {}
    for split, units in SPLITS.items():
        if split == '训练' and not train: continue
        ds = original.NCMAPSSPatchDataset(x,y,units,L=100,P=10,S=10,downsample=10,shuffle_windows=split=='训练',seed=42)
        batch = DataLoader(ds, batch_size=256,shuffle=False,num_workers=0)
        result[split] = original.load_data_for_ml(batch,10,35,10,verbose=False)
        print(split, result[split][0].shape, flush=True)
    return result


def evaluate(split, runner, data, rows):
    x,y,units,ends = data
    pred = np.maximum(0.,runner.predict(x))
    error = pred-y
    if not np.isfinite(error).all(): raise ValueError('Non-finite window error')
    last = [np.flatnonzero(units==u)[np.argmax(ends[units==u])] for u in np.unique(units)]
    for name, e, unit in [('全部窗口',error,'窗口'),('每台发动机末窗',error[last],'台发动机')]:
        nasa,_=original.nasa_score(e)
        values={'RMSE':float(np.sqrt(np.mean(e**2))), 'NASA(sum)':nasa}
        for metric, val in values.items():
            ref = REF[metric] if split=='测试' and name=='全部窗口' else ''
            digits = len(ref.partition('.')[2]); same = ('是' if f'{val:.{digits}f}'==ref else '否') if ref else '无同口径历史值'
            rows.append([NAME,'N-CMAPSS DS02',42,f'{split}集/{name}',len(e),unit,metric,ref,f'{val:.9f}',same])
        print(split,name,values,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrain',action='store_true', help='Rebuild the fixed 500-tree model before reloading')
    parser.add_argument('--cache',type=Path, help='Optional original six-engine preprocessing arrays x{unit}/y{unit}.npy')
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    args=parser.parse_args()
    if args.retrain and args.device=='cuda' and not original.xgb.build_info().get('USE_CUDA'):
        raise RuntimeError('For this GPU training run, activate the vehicle environment (CUDA XGBoost 3.1.3)')
    original.set_seed(42)
    data=build_matrices(args.cache,args.retrain)
    options=SimpleNamespace(device=args.device,seed=42)
    if args.retrain:
        runner=original.MLRunner('xgboost',options)
        runner.fit(*data['训练'][:2],*data['验证'][:2]); del data['训练']; gc.collect()
        before=runner.predict(data['测试'][0]); pending=WEIGHT.with_name('pending.ubj')
        runner.model.save_model(pending); pending.replace(WEIGHT); del runner
    runner=original.MLRunner('xgboost',options)
    runner.model.load_model(WEIGHT)
    # XGBoost's UBJ persists the trees, while prediction-device selection is runtime configuration.
    runner.model.set_params(device=args.device)
    if args.retrain:
        after = runner.predict(data['测试'][0])
        difference = float(np.max(np.abs(before-after)))
        print('Max abs prediction difference before vs after reload:', difference, flush=True)
        if difference != 0:
            raise ValueError(f'Reloaded model changed predictions on the same device: {difference}')
    rows=[]
    for split in ('验证','测试'):
        evaluate(split,runner,data[split],rows)
    write_csv('xgb_metrics.csv',HEADER,rows)
    digest=hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    write_csv('xgb_files.csv',FILES,[['N-CMAPSS DS02','RUL',NAME,42,'重新训练并复测','原脚本固定500棵树；验证集监测，无早停','Time-Series-Library/exp/run_cmapss_ml.py',WEIGHT.name,digest,'原代码的持久化被注释；重新保存并验证加载预测'],['N-CMAPSS DS02','RUL','RSF（表10）','未核实','未找到匹配模型或权重','原项目 DS02 的 rf 分支为 RandomForestRegressor，无法核实对应 RSF','用户提供表10','','','表10参考：RMSE 9.13，NASA(sum) 17798']])
    merge_tables()
    (HERE/'运行环境.json').write_text(json.dumps(dict(xgboost=original.xgb.__version__,device=args.device,
        seed=42,feature_width=int(data['测试'][0].shape[1]),preprocessing_fit_units=original.TRAIN_UNITS,
        train_units=SPLITS['训练'], validation_units=SPLITS['验证'],test_units=SPLITS['测试']),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
