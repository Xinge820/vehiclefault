import csv
import os
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
LIB=PROJECT/'baselines/scania'
DATA=PROJECT/'dataset/scania'
HEADER="模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致".split(',')
MANIFEST="数据集,任务,模型,种子或折,状态,选模依据,来源,归档文件,SHA256,说明".split(',')

def rows_to(path, header, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def compare(model,seed,scope,n,metric,value,ref='',precision=None):
    import math
    if not math.isfinite(value): raise ValueError((model,scope,metric,value))
    if ref in ('',None):
        historical=''; match='无历史值'
    else:
        historical=str(ref)
        precision=precision if precision is not None else len(historical.partition('.')[2])
        historical=f'{float(ref):.{precision}f}'
        match='是' if f'{value:.{precision}f}'==historical else '否'
    return [model,'Scania',seed,scope,n,'辆车',metric,historical,f'{value:.9f}',match]
