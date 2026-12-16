"""NASA Battery 四折对比。主方法使用原 RUL 入口，各基线复用原训练器和预测函数。"""
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import mean

import numpy as np
import pandas as pd
import torch

PROJECT = Path(os.environ["PROJECT_ROOT"])
ARCHIVE = Path(os.environ["ARCHIVE_ROOT"])
WEIGHTS = Path(os.environ["WEIGHTS_DIR"])
OUT = Path(os.environ["RUN_DIR"])/"battery"
SEQUENCES = PROJECT/"dataset/battery/sequences"
REFERENCE = ARCHIVE/"baseline/battery"
IDS = ("B0005", "B0006", "B0007", "B0018")
NAMES = {"linear":"LINEAR", "rf":"RF", "xgb":"XGBoost", "lgbm":"LightGBM",
         "lstm":"LSTM", "transformer":"Transformer", "patchtst":"PatchTST"}
SEQUENTIAL = {"lstm","transformer","patchtst"}
DEVICE = os.environ.get("DEVICE","cuda")
CHECK = os.environ.get("CHECK_ONLY")=="1"


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def required(path):
    if not path.is_file():
        raise FileNotFoundError(path)


def model_path(folder, name, task, bid):
    ext = "pt" if name in SEQUENTIAL else "pkl"
    return folder/f"{name}_{task}_{bid}.{ext}"


def check_inputs():
    for f in ("run_battery.py","BAAI__bge-m3_hf/config.json","BAAI__bge-m3_hf/pytorch_model.bin",
              "baselines/battery/train_battery_models.py"):
        required(PROJECT/f)
    required(ARCHIVE/"battery/evaluate.py")
    required(REFERENCE/"evaluate.py")
    for b in IDS:
        required(REFERENCE/"留出循环"/f"{b}.csv")
        for prefix in ("X","y"):
            required(SEQUENCES/f"{prefix}_{b}.npy")


def train():
    print("Battery：提出方法 RUL；7 种基线分别拟合 RUL 与 SOH，4 个留一电池折。", flush=True)
    if CHECK:
        return
    dst = WEIGHTS/"battery"
    baselines = dst/"baseline"
    baselines.mkdir(parents=True,exist_ok=False)
    args = [sys.executable,"-m","run_battery","--seq_dir",str(SEQUENCES),
            "--save_dir",str(dst),"--bge_model",str(PROJECT/"BAAI__bge-m3_hf"),"--device",DEVICE,
            "--seed","42","--test_batteries",",".join(IDS)]
    (dst/"config.json").write_text(json.dumps({"proposed_command":args,"source":"run_battery.py",
                  "baseline_epochs":100,"seed":42,"held_out":IDS,"baseline_tasks":["rul","soh"],
                  "sequence_inputs":str(SEQUENCES),"held_out_cycles":str(REFERENCE/"留出循环")},
                  ensure_ascii=False,indent=2)+"\n")
    subprocess.run(args, cwd=PROJECT, check=True)
    replay = module("battery_baseline_eval", REFERENCE/"evaluate.py")
    orig = replay.training
    orig.RESULTS_DIR = OUT
    orig.MODELS_DIR = baselines
    import random
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    dfs = {b:pd.read_csv(REFERENCE/"留出循环"/f"{b}.csv") for b in IDS}
    folds = [{"test_battery":b,"train":pd.concat([dfs[i] for i in IDS if i!=b], ignore_index=True),"test":dfs[b]} for b in IDS]
    inputs = {b:{k:np.load(SEQUENCES/f"{k}_{b}.npy") for k in ("X","y")} for b in IDS}
    for name in NAMES:
        for task in ("rul","soh"):
            if name in SEQUENTIAL:
                orig.run_seq_loo(inputs,name,task,epochs=100)
            else:
                orig.run_sklearn_loo(folds,name,task)
            for b in IDS:
                required(model_path(baselines,name,task,b))
    for b in IDS:
        required(dst/f"battery_rul_{b}.pt")


def test():
    main_dir = WEIGHTS/"battery"
    baseline_dir = REFERENCE/"模型" if WEIGHTS==ARCHIVE else main_dir/"baseline"
    proposed = [main_dir/f"battery_rul_{b}.pt" for b in IDS]
    rows, missing = [], ["提出方法 SOH：现有主模型训练入口及权重仅支持 RUL"]
    if not any(p.is_file() for p in proposed) and not baseline_dir.is_dir():
        raise FileNotFoundError(main_dir)
    def add(name,task,protocol,scores):
        for metric in ("MAE","RMSE"):
            for bid, vals in scores.items():
                value = float(vals[metric])
                if not math.isfinite(value):
                    raise ValueError(f"{name} {task} {bid} {metric} 不是有限数值")
                scope = f"{task.upper()} {protocol} 留出 {bid}"
                rows.append([name,metric,value,scope,"42",scope])
            if len(scores)==len(IDS):
                scope = f"{task.upper()} {protocol} 四折等权平均"
                rows.append([name,"Mean "+metric,mean(float(d[metric]) for d in scores.values()),scope,"42",scope])
    absent = [p.name for p in proposed if not p.is_file()]
    if absent:
        missing.append("提出方法 RUL 缺少完整四折："+", ".join(absent))
    elif not CHECK:
        replay = module("battery_proposed_eval",ARCHIVE/"battery/evaluate.py")
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            replay.HERE = Path(tmp)
            for p in proposed:
                (replay.HERE/p.name).symlink_to(p)
            replay.main(torch.device(DEVICE),16)
            report=json.loads((replay.HERE/"results.json").read_text())
        add("提出方法","rul","30循环窗口",{b:d["metrics"] for b,d in report["folds"].items()})
    baseline = None if CHECK else module("battery_baseline_eval",REFERENCE/"evaluate.py")
    for task in ("rul","soh"):
        for name, label in NAMES.items():
            scores={}
            for b in IDS:
                p = model_path(baseline_dir,name,task,b)
                if not p.is_file():
                    missing.append(f"{label} {task.upper()} {b}：缺少 {p.name}")
                elif not CHECK:
                    y,pred,_ = baseline.predict(p,name,task,b,torch.device(DEVICE))
                    if y.shape != pred.shape or not np.isfinite(pred).all():
                        raise ValueError(f"预测无效 {p}")
                    scores[b]=baseline.training.compute_metrics(y,pred)
            if scores:
                add(label,task,"30循环窗口" if name in SEQUENTIAL else "逐循环",scores)
    for message in missing:
        print(message)
    if not CHECK:
        with (OUT/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["model","metric","value","scope","seed","comparison_group"]); w.writerows(rows)
        (OUT/"缺项.txt").write_text("\n".join(missing)+"\n")
        if not rows:
            raise RuntimeError("本次没有可评估的电池权重")


if __name__=="__main__":
    check_inputs()
    {"train":train,"test":test}[sys.argv[1]]()
