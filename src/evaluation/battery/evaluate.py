"""Evaluate the four archived NASA Battery checkpoints on their held-out batteries."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import run_battery as training


def main(device, batch_size):
    training.set_seed(42)
    # Architecture and evaluation parameters from run_battery.sh and its training entry.
    args = SimpleNamespace(
        bge_model=str(ROOT / "BAAI__bge-m3_hf"), bge_pooling="cls", bge_max_len=256,
        reprog_heads=4, reprog_dropout=0.1, router_scale=5.0, num_experts=3,
        patch_len=5, rformer_dim=128, rformer_head=4, rformer_layer=2,
        moe_hidden=256, moe_out=128, moe_layers=2, moe_dropout=0.1,
        lora_r=16, lora_alpha=32.0,
    )
    preprocessor = training.BatteryPreprocessor(window_size=30, patch_len=5, stride=5)
    folds = preprocessor.build_loo_folds(ROOT / "dataset/battery/sequences")
    expected = set(training.BATTERY_IDS)
    if {fold["test_battery"] for fold in folds} != expected or len(folds) != len(expected):
        raise ValueError(f"Expected one held-out fold for each of {sorted(expected)}")
    model = training.build_model(args, device)
    results = {}
    for fold in folds:
        battery = fold["test_battery"]
        state = torch.load(HERE / f"battery_rul_{battery}.pt", weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
        count = len(state)
        del state
        ds = training.BatteryRULDataset(fold["test"])
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=training.collate_fn)
        metrics = training.evaluate(model, loader, device, fold["rul_max"])
        if not all(np.isfinite(v) for v in metrics.values()):
            raise ValueError(f"Non-finite held-out metric for {battery}: {metrics}")
        results[battery] = {"device": str(device), "windows": len(ds), "training_rul_max": fold["rul_max"],
                            "strict_state_entries": count, "metrics": metrics}
        print(battery, results[battery], flush=True)

    means = {key: float(np.mean([r["metrics"][key] for r in results.values()]))
             for key in ("MAE", "RMSE", "R2")}
    output = {"evaluation_seed": 42, "batch_size": batch_size, "training_seed_verified": False, "folds": results, "macro": means}
    temp = HERE / "results.json.tmp"
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(HERE / "results.json")
    write_table(results, means)


def write_table(results, means):
    columns = ["模型", "数据集", "种子", "评估口径", "评估对象数", "单位", "指标", "历史值", "实测值", "日志精度一致"]
    groups = [(bid, fold["windows"], "窗口", fold["metrics"]) for bid, fold in results.items()]
    groups.append(("四折等权平均", len(results), "电池", means))
    temp = HERE / "指标.csv.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for name, count, unit, metrics in groups:
            for key, value in metrics.items():
                writer.writerow(["主模型", "NASA Battery", "42（复测，训练未核实）", "留一电池 " + name, count, unit,
                                 "RUL " + key, "", f"{value:.9f}", "无历史日志"])
    temp.replace(HERE / "指标.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    options = parser.parse_args()
    main(torch.device(options.device), options.batch_size)
