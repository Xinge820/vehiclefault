"""Rebuild the original DS02 regression forest and compare its predictions with Table 10."""
import argparse
import csv
import gc
import hashlib
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import 复测 as study

HERE=Path(__file__).resolve().parent
NAME='RandomForestRegressor（原 rf 分支）'
WEIGHT=HERE/'rf_ds02_seed42.joblib'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrain',action='store_true'); parser.add_argument('--cache',type=Path)
    parser.add_argument('--jobs',type=int,default=8); args=parser.parse_args()
    study.original.set_seed(42)
    data=study.build_matrices(args.cache,args.retrain)
    runner=study.original.MLRunner('rf',SimpleNamespace(seed=42))
    if args.retrain:
        # Limit concurrent trees while keeping all seeds, features and training examples unchanged.
        runner.model.set_params(n_jobs=args.jobs)
        runner.fit(*data['训练'][:2],*data['验证'][:2]); del data['训练'];gc.collect()
        runner.model.set_params(n_jobs=1)
        before=runner.predict(data['测试'][0]); tmp=WEIGHT.with_suffix('.tmp')
        joblib.dump(runner.model,tmp,compress=3); tmp.replace(WEIGHT)
    runner.model=joblib.load(WEIGHT); runner.model.set_params(n_jobs=1)
    if args.retrain:
        delta=float(np.max(np.abs(before-runner.predict(data['测试'][0])))); print('Max abs prediction difference after reload:',delta)
        if delta!=0:raise ValueError('Regression forest reload changed predictions')
    rows=[]
    study.NAME=NAME; study.REF={'RMSE':'9.13','NASA(sum)':'17798'}
    for split in ('验证','测试'):study.evaluate(split,runner,data[split],rows)
    digest=hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    study.write_csv('rf_metrics.csv',study.HEADER,rows)
    study.write_csv('rf_files.csv',study.FILES,[['N-CMAPSS DS02','RUL',NAME,42,'重新训练并复测','原代码固定100棵回归树，拟合后保存','Time-Series-Library/exp/run_cmapss_ml.py 的 rf 分支',WEIGHT.name,digest,'与表10 RSF 作数值核对。本模型无生存事件输入或生存函数。']])
    study.merge_tables()


if __name__=='__main__':main()
