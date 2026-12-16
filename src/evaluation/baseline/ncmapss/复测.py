"""Evaluate the archived N-CMAPSS baseline checkpoints on DS02."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "baselines/ncmapss"), str(PROJECT)]
from exp import run_cmapss as tsl
from experiment import run_comparison_baselines as gru
from data_provider.preprocess_cmapss import preprocess_pipeline

# Backbone, downsampling, window length, patch length, width, FF width, depth, FFT top-k.
CONFIG = {
    "ncmapss_ds02_bilstm": ("bilstm", 10, 50, 10, 128, 256, 2, 5),
    "ncmapss_ds02_itransformer": ("itransformer", 2, 100, 5, 128, 256, 2, 5),
    "ncmapss_patchtst_baseline": ("patchtst", 10, 50, 10, 128, 256, 2, 5),
    "ncmapss_rul_baseline": ("patchtst", 10, 50, 10, 128, 256, 2, 5),
    "ncmapss_ds02_timemixer": ("timemixer", 10, 100, 10, 64, 128, 2, 5),
    "ncmapss_ds02_timesnet": ("timesnet", 10, 50, 10, 128, 256, 2, 2),
    "ncmapss_ds02_timesnet_rational": ("timesnet", 10, 100, 10, 64, 128, 3, 5),
}
SPLITS = {"验证": [18, 20], "测试": [11, 14, 15]}
HEADER = "模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致".split(",")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, header):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(header)
        out.writerows(rows)
    temp.replace(path)


def evaluate(model_id, device, x, y):
    state = torch.load(HERE / "weights" / (model_id + ".pt"), mmap=True, weights_only=True, map_location="cpu")
    if model_id in CONFIG:
        backbone, down, length, patch, width, ff, depth, top = CONFIG[model_id]
        cfg = SimpleNamespace(d_model=width, n_heads=4, d_ff=ff, e_layers=depth, top_k=top,
                              num_kernels=6, dropout=0.1, embed="timeF", freq="h")
        model = tsl.build_rul_baseline(backbone, cfg, 35, length // patch, patch)
    else:
        model = gru.GRURegressor(35, 128, 2, 0.2)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    results = {"state_entries": len(state), "splits": {}}
    for split, units in SPLITS.items():
        if model_id in CONFIG:
            dataset = tsl.NCMAPSSPatchDataset(x, y, units, length, patch, 10, down, shuffle_windows=False)
            measured = tsl.eval_rul_rmse_nasa(model, DataLoader(dataset, batch_size=64), device, mode=split)
            all_values = {k:v for k,v in measured["overall"].items()}
            last_values = {k:v for k,v in measured["per_unit_last"].items() if k!="n_units"}
            fields = {"RMSE": "rmse", "NASA(sum)": "nasa_sum", "NASA(mean)": "nasa_mean"}
            windows = {k:all_values[v+"_all_windows"] for k,v in fields.items()}
            last = {k:last_values[v+"_last_window"] for k,v in fields.items()}
        else:
            xds = {u: x[u][::10] for u in units}
            yds = {u: y[u][::10] for u in units}
            dataset = gru.NCMAPSSWindowDataset(xds, yds, units, 50, 1, None, 42)
            measured = gru.evaluate_regressor(model, DataLoader(dataset, batch_size=64), device, None)
            windows = {k:v for k,v in measured.items() if not k.startswith("last_")}
            last = {k.removeprefix("last_"):v for k,v in measured.items() if k.startswith("last_")}
        if not all(math.isfinite(v) for v in (*windows.values(), *last.values())):
            raise ValueError(f"{model_id} {split} produced non-finite metrics")
        results["splits"][split] = dict(n=len(dataset), engines=units, all=windows, last=last)
        print(model_id, split, len(dataset), windows, flush=True)
    return results


def summarize():
    rows = []
    names = {Path(item["归档文件"]).stem: item for item in read_csv(HERE / "清单.csv") if item["归档文件"].startswith("weights/")}
    for directory in ("结果", "历史预处理复测"):
        for path in sorted((HERE / directory).glob("*.json")):
            key = path.stem
            item = names[key]
            result = json.loads(path.read_text())
            hist = {}
            if key == "gru_gpu_full":
                hist = {r["metric"]:r["baseline"] for r in read_csv(HERE / "历史/gru_gpu_full.csv")}
            fit_count = len(result["fit_units"])
            for split, values in result["splits"].items():
                scopes = (("all", "全部窗口", values["n"], "窗口"), ("last", "每台发动机末窗", len(values["engines"]), "台发动机"))
                for level, name, n, unit in scopes:
                    for metric, actual in values[level].items():
                        ref = hist.get(metric, "") if split == "测试" and level == "all" else ""
                        same = "无同口径历史值"
                        if ref:
                            digits = len(ref.partition(".")[2])
                            same = "是" if format(actual, f".{digits}f") == ref else "否"
                        scope = f"{split}集/{name}（归一化拟合{fit_count}台）"
                        rows.append([item["模型"], "N-CMAPSS DS02", item["种子或折"], scope, n, unit, metric, ref, format(actual, ".9f"), same])
    tree_metrics = HERE / "trees/metrics.csv"
    if tree_metrics.exists():
        rows.extend([[row[column] for column in HEADER] for row in read_csv(tree_metrics)])
    tree_files = HERE / "trees/files.csv"
    if tree_files.exists():
        catalog = HERE / "清单.csv"
        tree_rows = read_csv(tree_files)
        tree_names = {r["模型"] for r in tree_rows}
        items = [r for r in read_csv(catalog) if not r["归档文件"].startswith("trees/") and r["模型"] not in tree_names]
        fields = list(items[0])
        for row in tree_rows:
            if row["归档文件"]:
                row["归档文件"] = "trees/" + row["归档文件"]
            items.append(row)
        write_rows(catalog, [[r[c] for c in fields] for r in items], fields)
    write_rows(HERE / "指标.csv", rows, HEADER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["tsl", "gru", "all"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", nargs="+", choices=[*CONFIG,"gru","gru_gpu_full"])
    args = parser.parse_args()
    folder = HERE / "结果"
    folder.mkdir(exist_ok=True)
    tsl.set_seed(42)
    for is_gru, group_ids in [(False, list(CONFIG)), (True, ["gru_gpu_full", "gru"])]:
        ids = [k for k in group_ids if not args.models or k in args.models]
        if not ids or (args.group!="all" and (args.group=="gru")!=is_gru):
            continue
        fit_units = gru.TRAIN_UNITS if is_gru else [2,5,10,16]
        h5 = PROJECT / "assets/dataset/N_CMAPSS/N-CMAPSS_DS02-006.h5"
        df, cols, x, y, cycle, normalizer, scaler = preprocess_pipeline(str(h5), train_units=fit_units)
        del df, cycle, normalizer, scaler
        for key in ids:
            res = evaluate(key, args.device, x, y)
            res.update(model=key, fit_units=fit_units, device=args.device, input=str(h5))
            tmp = folder / (key+".tmp")
            tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
            tmp.replace(folder / (key+".json"))
        del x,y
    if args.group=="all" and not args.models:
        summarize()


if __name__ == "__main__":
    main()
