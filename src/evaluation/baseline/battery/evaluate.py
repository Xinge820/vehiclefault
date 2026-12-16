"""Replay the saved NASA battery baselines on the original held-out batteries."""
import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SOURCE = PROJECT / 'baselines/battery'
sys.path.insert(0, str(SOURCE))
import train_battery_models as training

NAMES = {'linear': 'Ridge', 'lgbm': 'LightGBM', 'rf': 'RandomForest', 'xgb': 'XGBoost',
         'lstm': 'LSTM', 'patchtst': 'PatchTST', 'transformer': 'Transformer'}
COLUMNS = '模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致'.split(',')
METRICS = ['MAE', 'RMSE', 'R2']


def predict(path, model, task, battery, device):
    if path.suffix == '.pkl':
        data = pd.read_csv(HERE / '留出循环' / f'{battery}.csv')
        assert set(data.battery) == {battery}
        x, y = training.get_feat_target(data, task)
        with path.open('rb') as stream:
            estimator = pickle.load(stream)
        if model in ('rf', 'xgb', 'lgbm'):
            estimator.set_params(n_jobs=2)
        if estimator.n_features_in_ != x.shape[1]:
            raise ValueError(f'{path.name} feature count mismatch')
        return y, estimator.predict(x), {'estimator': type(estimator).__name__, 'fitted_features': x.shape[1]}

    seqs = SOURCE / 'processed/sequences'
    x = np.load(seqs / f'X_{battery}.npy')
    y = np.load(seqs / f'y_{battery}.npy')[:, {'soh': 0, 'rul': 1}[task]]
    valid = ~np.isnan(y)
    x, y = x[valid], y[valid]
    if model == 'patchtst':
        net = training.PatchTSTModel(input_size=x.shape[2], seq_len=x.shape[1]).net
    elif model == 'lstm':
        net = training.LSTMModel(input_size=x.shape[2]).net
    else:
        net = training.TransformerModel(input_size=x.shape[2]).net
    state = torch.load(path, weights_only=True, map_location='cpu')
    net.load_state_dict(state, strict=True)
    net.to(device).eval()
    with torch.no_grad():
        predictions = net(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
    return y, predictions, {'strict_state_entries': len(state)}


def main(device):
    torch.manual_seed(42)
    summary = pd.read_csv(HERE / '历史/metrics_summary.csv').set_index(['model', 'task', 'test_battery'])
    details, rows = [], []
    groups = {}
    with (HERE / '清单.csv').open(encoding='utf-8-sig',newline='') as stream:
        inventory = [r for r in csv.DictReader(stream) if r['归档文件']]
    for row in inventory:
        path = HERE / row['归档文件']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['SHA256']:
            raise ValueError(f'Invalid SHA-256 for {path}')
        model, task, battery = path.stem.split('_')
        older = path.parent.name == 'truck'
        name = row['模型']
        label = f'{task.upper()} 留一电池 {battery}'
        seed = '确定性求解' if model == 'linear' else ('训练种子未记录' if path.suffix == '.pt' else '42（训练配置）')
        y, pred, meta = predict(path, model, task, battery, device)
        if pred.shape != y.shape or not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid predictions for {path.name}')
        metrics = training.compute_metrics(y, pred)
        unit = '循环记录' if path.suffix == '.pkl' else '窗口'
        ref = None
        if not older:
            ref_df = pd.read_csv(HERE / f'历史/逐样本/predictions_{model}_{task}.csv')
            part = ref_df[ref_df.test_battery == battery]
            targets = part[task.upper()].to_numpy().astype(y.dtype)
            if not np.allclose(targets, y, rtol=1e-7, atol=1e-6):
                raise ValueError(f'Historical targets/order differ for {path}')
            hist_pred = part.y_pred.to_numpy().astype(pred.dtype)
            meta['max_abs_diff_vs_historical_prediction'] = float(np.max(np.abs(hist_pred-pred)))
            key = (model, task, battery)
            if key in summary.index:
                ref = {m: float(summary.loc[key,m]) for m in METRICS}
                meta['reference'] = '历史/metrics_summary.csv'
            else:
                ref = training.compute_metrics(targets, hist_pred)
                meta['reference'] = f'历史/逐样本/predictions_{model}_{task}.csv'
        for metric in METRICS:
            rows.append(metric_row(name, seed, label, len(y), unit, metric, metrics, ref))
        details.append(dict(file=row['归档文件'], model=name, task=task, held_out=battery, n=len(y),
                            metrics=metrics, historical=ref, **meta))
        groups.setdefault((name,task,seed), []).append((battery,metrics,ref))
    for (name,task,seed), folds in groups.items():
        if {r[0] for r in folds}!=set(training.BATTERY_IDS) or len(folds)!=4:
            raise ValueError(f'Incomplete folds for {name} {task}')
        mean = {m: np.mean([r[1][m] for r in folds]) for m in METRICS}
        ref = {m: np.mean([r[2][m] for r in folds]) for m in METRICS} if all(r[2] for r in folds) else None
        for metric in METRICS:
            rows.append(metric_row(name, seed, f'{task.upper()} 四折等权平均', 4, '电池', metric, mean, ref))
        print(name,task,{m: float(x) for m,x in mean.items()},flush=True)
    temp = HERE / '指标.csv.tmp'
    with temp.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out); w.writerow(COLUMNS); w.writerows(rows)
    temp.replace(HERE / '指标.csv')
    temp = HERE / '复测结果.json.tmp'
    temp.write_text(json.dumps({'device': str(device), 'torch': str(torch.__version__), 'weights': details},
                               ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(HERE / '复测结果.json')


def metric_row(name, seed, scope, count, unit, metric, metrics, ref):
    historical = f'{ref[metric]:.4f}' if ref is not None else ''
    value = metrics[metric]
    match = ('是' if f'{value:.4f}'==historical else '否') if historical else '无对应历史值'
    return [name, 'NASA Battery', seed, scope, count, unit, metric, historical, f'{value:.9f}', match]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    main(torch.device(parser.parse_args().device))
