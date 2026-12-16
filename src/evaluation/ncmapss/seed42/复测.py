import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_cmapss import NCMAPSSPatchDataset, eval_rul_rmse_nasa, set_seed
from src.data.preprocess_cmapss import TRAIN_UNITS, preprocess_pipeline
from encoder_55a9df7 import HybridBGEEncoder
import model_pooling_cad278e as full_model


SPLITS = {"验证": [18, 20], "测试": [11, 14, 15]}
HISTORICAL = {
    "验证": {"all": ["5.27", "3.76", "8825", "0.53"], "last": ["2.97", "2.66", "0.63", "0.32"]},
    "测试": {"all": ["5.89", "", "7553", ""], "last": ["1.68", "", "0.40", ""]},
}


def write_report(results):
    report = HERE / "复测结果.json"
    report.with_suffix(".tmp").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    report.with_suffix(".tmp").replace(report)
    out = HERE / "指标.csv"
    with out.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow("模型,数据集,种子,评估口径,评估对象数,单位,指标,历史值,实测值,日志精度一致".split(","))
        for split, summary in results["复测"].items():
            res = summary["指标"]
            for level, number, unit, values in [
                ("all", summary["窗口数"], "窗口", res["overall"]),
                ("last", len(summary["发动机"]), "台发动机", res["per_unit_last"]),
            ]:
                suffix = "all_windows" if level == "all" else "last_window"
                scope = "全部窗口" if level == "all" else "每台发动机最后窗口"
                for label, key, historical in zip(["RMSE", "MAE", "NASA(sum)", "NASA(mean)"],
                        ["rmse", "mae", "nasa_sum", "nasa_mean"], HISTORICAL[split][level]):
                    val = values[f"{key}_{suffix}"]
                    precision = len(historical.partition(".")[2])
                    match = ("是" if f"{val:.{precision}f}" == historical else "否") if historical else "无历史值"
                    writer.writerow(["主模型", "N-CMAPSS DS02", "42（启动脚本，训练未核实）", f"{split}集/{scope}", number, unit, label,
                                     historical, f"{val:.9f}", match])
    out.with_suffix(".tmp").replace(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--h5", type=Path, default=ROOT / "assets/dataset/N_CMAPSS/N-CMAPSS_DS02-006.h5")
    args = parser.parse_args()
    set_seed(42)
    print("从 HDF5 重新拟合预处理并生成窗口", flush=True)
    df, cols, x, y, cycles, debiaser, scaler = preprocess_pipeline(str(args.h5), train_units=TRAIN_UNITS)
    del df, cycles, debiaser, scaler
    run(x, y, len(cols), args.device, args.h5)


def run(x, y, ncols, device, h5):
    set_seed(42)
    ds = {s: NCMAPSSPatchDataset(x, y, ids, ncols, 50, 10, 10, downsample=10,
                                pad_value=-99, shuffle_windows=False, seed=42)
          for s, ids in SPLITS.items()}
    sizes = {s: len(d) for s, d in ds.items()}
    if sizes != {"验证": 16580, "测试": 12524}:
        raise ValueError(f"窗口数与原日志不符 {sizes}")
    with torch.serialization.safe_globals([SimpleNamespace]):
        checkpoint = torch.load(HERE / "ablation_cmapss_full.pt", map_location="cpu", mmap=True, weights_only=True)
    cfg = checkpoint["config"]
    cfg.bge_cfg.model = str(ROOT / "BAAI__bge-m3_hf")
    full_model.HybridBGEEncoder = HybridBGEEncoder
    model = full_model.ScaniaFaultModel(cfg)
    state = checkpoint["model_state_dict"]
    # These tokenizer-derived buffers store the training prompts verbatim as embeddings.
    for name in ("concept_emb", "static_prompt_emb", "static_prompt_mask"):
        saved = state[f"sem_encoder.{name}"]
        model.sem_encoder.register_buffer(name, torch.empty_like(saved))
    model.load_state_dict(state, strict=True, assign=True)
    results = {"数据来源": str(h5), "种子": 42, "严格加载的张量数": len(state),
               "检查点原始记录": {k: checkpoint[k] for k in ("epoch", "val_rmse", "test_rmse", "val_nasa", "test_nasa")},
               "复测": {}}
    del state, checkpoint
    gc.collect()
    model.to(device).eval()
    for split, data in ds.items():
        print(f"{split} {len(data)} 个窗口", flush=True)
        metrics = eval_rul_rmse_nasa(model, DataLoader(data, batch_size=64), device, mode=split)
        results["复测"][split] = {"发动机": SPLITS[split], "窗口数": len(data), "指标": metrics}
        print(split, metrics["overall"], flush=True)
        write_report(results)


if __name__ == "__main__":
    main()
