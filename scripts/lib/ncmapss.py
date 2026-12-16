"""Train the available Table 10 models or evaluate their saved checkpoints on DS02."""
import csv
import gc
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(os.environ["PROJECT_ROOT"]).resolve()
ARCHIVE = Path(os.environ["ARCHIVE_ROOT"]).resolve()
RUN = Path(os.environ["RUN_DIR"]).resolve()
WEIGHTS = Path(os.environ["WEIGHTS_DIR"]).resolve()
MODE = sys.argv[1]
CHECK = os.getenv("CHECK_ONLY") == "1"
DEVICE = os.getenv("DEVICE", "cuda")
BASE = ARCHIVE / "baseline/ncmapss"
SOURCE = PROJECT / "baselines/ncmapss"
FULL = ARCHIVE / "ncmapss/seed42"
H5 = PROJECT / "assets/dataset/N_CMAPSS/N-CMAPSS_DS02-006.h5"
NEW = (RUN / "weights" if MODE == "train" else WEIGHTS) / "ncmapss"
ARCHIVED = MODE == "test" and WEIGHTS == ARCHIVE
OUTPUT = RUN / "ncmapss"

# Model name, original checkpoint ID, units used to fit the preprocessing, downsampling, length, patch.
DEEP = {
    "TimesNet": ("ncmapss_ds02_timesnet", 4, 10, 50, 10),
    "PatchTST": ("ncmapss_patchtst_baseline", 4, 10, 50, 10),
    "iTransformer": ("ncmapss_ds02_itransformer", 4, 2, 100, 5),
    "BiLSTM": ("ncmapss_ds02_bilstm", 6, 10, 50, 10),
}
MAIN = "提出方法"
TREE = "XGBoost"
MODELS = [MAIN, *DEEP, TREE]
FIELDNAMES = ["model", "metric", "value", "scope", "seed", "comparison_group", "n", "checkpoint", "status"]
RSF_REASON = "表10的随机生存森林缺原训练和评估实现；现有普通随机森林回归属于另一模型。"


def checkpoint(model):
    if model == MAIN:
        return (FULL if ARCHIVED else NEW/"seed42")/"ablation_cmapss_full.pt"
    group = BASE if ARCHIVED else NEW
    if model == TREE:
        return group/"trees/xgboost_ds02_seed42.ubj"
    return group/"weights"/(DEEP[model][0]+".pt")


def recipe(model):
    common = dict(seed=42, h5_path=str(H5), num_workers=8, device=DEVICE, batch_size=64,
                  kmeans_k=20, kmeans_subsample=300000, kmeans_batch_size=4096, kmeans_min_count=2000,
                  save_path=str(checkpoint(model)))
    if model == MAIN:
        return dict(common, epochs=100, lr=1e-4, weight_decay=1e-3, patience=10, downsample=10,
                    win_len=50, win_stride=10, patch_len=10, rformer_dim=128, rformer_head=4,
                    rformer_layer=2, num_experts=3, moe_hidden=512, moe_out=128, moe_layers=2,
                    moe_dropout=.1, lora_r=32, lora_alpha=64, bge_model=str(PROJECT/"BAAI__bge-m3_hf"),
                    reprog_heads=4, reprog_dropout=.1, router_scale=5., w_dim=4, tail_ratio=.3,
                    instab_thr=0., wear_thr=0., q_instab=.8, q_wear=.8)
    _, _, down, length, patch = DEEP[model]
    lstm = model=="BiLSTM"
    return dict(common, backbone=model.lower(), downsample=down, win_len=length, win_stride=10, patch_len=patch,
                epochs=50 if lstm else 80, lr=1e-3 if lstm else 3e-4, weight_decay=1e-4 if lstm else 1e-2,
                patience=10 if lstm else 12, reg_weight=0, min_delta=.01, max_norm=1., d_model=128,
                n_heads=4, d_ff=256, e_layers=2, dropout=.2 if lstm else .1, top_k=2 if model=="TimesNet" else 5,
                num_kernels=6, embed="timeF", freq="h")


def load_module(path, name):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pipeline(count):
    """Use fitted training transforms for new runs; reproduce the historical fit for archive files."""
    import joblib
    from data_provider import preprocess_cmapss as pp
    units = [2,5,10,16] if count == 4 else [2,5,10,16,18,20]
    saved = NEW/f"preprocessing_{count}.joblib"
    if not ARCHIVED and saved.exists():
        cfg = joblib.load(saved)
        if cfg["fit_units"] != units:
            raise ValueError(f"{saved}: wrong fit units")
        df = pp.load_h5_to_df(str(H5))
        cols = cfg["columns"]
        x,y,cycles = pp.split2seq(df,cols)
        x = pp.apply_condition_normalizer_to_seq(x,cols,cfg["debiaser"],pp.W_cols,pp.Xs_cols)
        x = pp.apply_global_zscore_to_seq(x,cols,cfg["xv_scaler"],pp.Xv_cols)
        return df,cols,x,y,cycles,cfg["debiaser"],cfg["xv_scaler"]
    if MODE == "test" and not ARCHIVED:
        raise FileNotFoundError(saved)
    result = pp.preprocess_pipeline(str(H5),train_units=units)
    if MODE == "train":
        tmp=saved.with_suffix(".tmp")
        joblib.dump(dict(fit_units=units,columns=result[1],debiaser=result[-2],xv_scaler=result[-1]),tmp)
        tmp.replace(saved)
    return result


def tree_data(ml,x,y,split):
    from torch.utils.data import DataLoader
    ids = {"train":[2,5,10,16], "val":[18,20], "test":[11,14,15]}[split]
    ds = ml.NCMAPSSPatchDataset(x,y,ids,L=100,P=10,S=10,downsample=10,shuffle_windows=split=="train",seed=42)
    return ml.load_data_for_ml(DataLoader(ds,batch_size=256,shuffle=False),10,35,10,verbose=False)


def tree(model_path, train, arrays=None):
    import numpy as np
    ml = load_module(SOURCE/"exp/run_cmapss_ml.py","ds02_original_ml")
    ml.set_seed(42)
    if arrays is None:
        df,cols,x,y,cycles,norm,scaler=pipeline(6)
        del df,cycles
    else:
        x,y,_=arrays
    method = DEVICE if DEVICE.startswith("cuda") and ml.xgb.build_info().get("USE_CUDA") else "cpu"
    print(f"XGBoost {ml.xgb.__version__} device={method}",flush=True)
    runner = ml.MLRunner("xgboost",SimpleNamespace(device=method,seed=42))
    if train:
        xx,yy,*_ = tree_data(ml,x,y,"train")
        xv,yv,*_ = tree_data(ml,x,y,"val")
        runner.fit(xx,yy,xv,yv)
        runner.model.save_model(model_path)
        params=runner.model.get_params()
        params["missing"]="NaN"
        return dict(seed=42,device=method,xgboost=ml.xgb.__version__,
                    estimator=params,window=100,downsample=10,stride=10)
    runner.model.load_model(model_path)
    runner.model.set_params(device=method)
    xt,yt,*_=tree_data(ml,x,y,"test")
    errors=np.maximum(0.,runner.predict(xt))-yt
    return len(yt),float(np.sqrt(np.mean(errors**2))),float(ml.nasa_score(errors)[0])


def train_one(name):
    path=checkpoint(name)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(f"已有本次运行权重 {path}")
    if name == TREE:
        settings=tree(path,True)
    else:
        settings=recipe(name)
        count=6 if name == MAIN else DEEP[name][1]
        if name == MAIN:
            replay=load_module(FULL/"复测.py","ds02_proposed_replay")
            import run_cmapss as trainer
            replay.full_model.HybridBGEEncoder=replay.HybridBGEEncoder
            trainer.ScaniaFaultModel=replay.full_model.ScaniaFaultModel
        else:
            from exp import run_cmapss as trainer
        trainer.preprocess_pipeline=lambda *args,**kw:pipeline(count)
        trainer.main(SimpleNamespace(**settings))
    if not path.is_file():
        raise RuntimeError(f"训练未保存权重 {path}")
    path.with_suffix(".json").write_text(json.dumps(settings,ensure_ascii=False,indent=2,default=str)+"\n")


def test_one(name, arrays):
    if name == TREE:
        return tree(checkpoint(name),False,arrays)
    if name == MAIN:
        module=load_module(FULL/"复测.py","ds02_proposed_replay")
        module.HERE=checkpoint(name).parent
        module.ROOT=PROJECT
        reports={}
        module.write_report=lambda report:reports.update(report)
        x,y,ncols=arrays
        module.run(x,y,ncols,DEVICE,H5)
        row=reports["复测"]["测试"]
        values=row["指标"]["overall"]
        return row["窗口数"],values["rmse_all_windows"],values["nasa_sum_all_windows"]
    module=load_module(BASE/"复测.py","ds02_deep_replay")
    module.HERE=checkpoint(name).parent.parent
    x,y,_=arrays
    row=module.evaluate(DEEP[name][0],DEVICE,x,y)["splits"]["测试"]
    return row["n"],row["all"]["RMSE"],row["all"]["NASA(sum)"]


def main():
    required=[H5,PROJECT/"run_cmapss.py",PROJECT/"BAAI__bge-m3_hf/config.json",
              PROJECT/"BAAI__bge-m3_hf/pytorch_model.bin",FULL/"复测.py",FULL/"model_pooling_cad278e.py",
              FULL/"encoder_55a9df7.py",BASE/"复测.py",SOURCE/"exp/run_cmapss.py",
              SOURCE/"data_provider/preprocess_cmapss.py",SOURCE/"exp/run_cmapss_ml.py"]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(p)
    sys.path[:0]=[str(SOURCE), str(PROJECT)]
    if MODE not in ("test","train"):
        raise ValueError(MODE)
    missing={"RSF":RSF_REASON}
    for name in MODELS:
        if MODE=="test" and not checkpoint(name).is_file():
            missing[name]=f"缺少权重 {checkpoint(name)}"
        elif MODE=="test" and not ARCHIVED:
            count=DEEP[name][1] if name in DEEP else 6
            prep=NEW/f"preprocessing_{count}.joblib"
            if not prep.is_file(): missing[name]=f"缺少本次训练的预处理 {prep}"
    for name,reason in missing.items():
        print(name,reason,flush=True)
    if CHECK:
        print(f"DS02 {MODE}: 数据和源码可用，{len(MODELS)-sum(k in MODELS for k in missing)}/{len(MODELS)} 个模型可运行；RSF 缺原实现。")
        if MODE=="test" and all(name in missing for name in MODELS):
            raise SystemExit(1)
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"missing.json").write_text(json.dumps(missing,ensure_ascii=False,indent=2)+"\n")
    rows=[]
    if MODE=="train":
        for name in MODELS:
            print(f"train DS02 {name}",flush=True)
            train_one(name)
            gc.collect()
    else:
        for count in (6,4):
            names = [name for name in MODELS if name not in missing and
                     (DEEP[name][1] if name in DEEP else 6)==count]
            if not names:
                continue
            df,columns,x,y,cycles,normalizer,scaler=pipeline(count)
            del df,cycles,normalizer,scaler
            for name in names:
                print(f"test DS02 {name}",flush=True)
                n,rmse,nasa=test_one(name,(x,y,len(columns)))
                if name in DEEP:
                    _,_,down,length,_=DEEP[name]
                else:
                    down,length=10,100 if name==TREE else 50
                expected={50:12524,100:12509}[length] if down==10 else 62658
                if n!=expected or not all(map(math.isfinite,(rmse,nasa))):
                    raise ValueError(f"DS02 {name} unexpected results {n}, {rmse}, {nasa}")
                group=f"DS02/test/11,14,15/down{down}/length{length}/stride10"
                for metric,value in (("RMSE",rmse),("NASA-Score",nasa)):
                    rows.append([name,metric,value,"测试集全部窗口",42,group,n,str(checkpoint(name)),"实测"])
            del x,y
            gc.collect()
    if MODE=="test":
        tmp=OUTPUT/"metrics.tmp"
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(FIELDNAMES);w.writerows(rows)
        tmp.replace(OUTPUT/"metrics.csv")
        if not rows:raise SystemExit("DS02 没有可评估的权重")


if __name__=="__main__":
    main()
