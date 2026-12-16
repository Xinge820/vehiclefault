"""按原训练脚本的 seed 42 验证划分，严格加载历史主模型并复算分类指标。"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

ARCHIVE = Path(__file__).resolve().parent
PROJECT = ARCHIVE.parent
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import run_aps
import run_chassis
from src.model_pooling import ScaniaFaultModel
from src.modules.bge_m3Encoder_aps import APSHybridBGEEncoder
from src.modules.bge_m3Encoder_chassis import ChassisHybridBGEEncoder

HEADER = ["模型", "数据集", "种子", "评估口径", "评估对象数", "单位", "指标", "历史值", "实测值", "日志精度一致"]


def evaluate(name, device):
    if name == "aps":
        run = run_aps
        dataset_cls, prep_cls = run.APSClsDataset, run.APSPreprocessor
        data = PROJECT / "dataset/aps/scania_aps_timeseries_long.csv"
        label = "APS"
        encoder = APSHybridBGEEncoder
        patch, max_patches, width, depth, rank, scale = 10, 50, 128, 2, 16, 20.0
    else:
        run = run_chassis
        dataset_cls, prep_cls = run.ChassisClsDataset, run.ChassisPreprocessor
        data = PROJECT / "dataset/chassis/brake_system_timeseries_long.csv"
        label = "底盘"
        encoder = ChassisHybridBGEEncoder
        patch, max_patches, width, depth, rank, scale = 8, 64, 256, 3, 64, 5.0

    dest = ARCHIVE / name / "seed42"
    run.set_seed(42)
    df = pd.read_csv(data)
    train_ids, val_ids = train_test_split(sorted(df.sequence_id.unique()), test_size=0.2, random_state=42)
    preprocessor = prep_cls(patch_len=patch, stride=patch, max_patches=max_patches)
    preprocessor.fit(df[df.sequence_id.isin(train_ids)])
    sequences = preprocessor.build_vehicle_sequences(df[df.sequence_id.isin(val_ids)], mode="val")
    dataset = dataset_cls(sequences, preprocessor)
    del df, sequences
    if len(dataset) != len(val_ids):
        raise ValueError("Sequence count differs from the held-out ID count")
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=run.collate_fn)
    bge_cfg = SimpleNamespace(model=str(PROJECT / "BAAI__bge-m3_hf"), pooling="cls", max_len=256,
                              reprog_heads=4, reprog_dropout=0.1, idx_459_in_hist=[],
                              router_scale=scale, num_experts=run.NUM_CLASSES)
    cfg = SimpleNamespace(task="classification", num_classes=run.NUM_CLASSES, encoder_cls=encoder,
                          patch_len=patch, input_channels=run.INPUT_DIM, d_model=width, nhead=4,
                          num_layers=depth, bge_cfg=bge_cfg, moe_hidden=512, moe_out=width,
                          moe_layers=2, moe_dropout=0.1, lora_r=rank, lora_alpha=2*rank,
                          num_experts=run.NUM_CLASSES)
    ckpt = dest / f"{name}_cls_best.pt"
    model = ScaniaFaultModel(cfg)
    state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True, assign=True)
    key_count = len(state)
    del state
    model.to(device)
    result = run.evaluate(model, loader, device)
    assert int(result["cm"].sum()) == len(val_ids)
    with (dest / "历史对比表.csv").open(encoding="utf-8-sig", newline="") as f:
        history = {row["metric"]: row["proposed"] for row in csv.DictReader(f)}
    metrics = {"Accuracy": result["acc"], "Macro-F1": result["f1_macro"]}
    with (dest / "指标.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for metric, value in metrics.items():
            reference = history[metric]
            match = format(value, ".4f") == reference
            writer.writerow(["主模型", label, "42（复测，训练未核实）", "训练选模验证（序列）", len(val_ids), "序列", metric, reference,
                             format(value, ".9f"), "是" if match else "否"])
    details = dict(checkpoint=ckpt.name, strict_state_keys=key_count, device=str(device), split_seed=42,
                   train_sequence_count=len(train_ids), validation_sequence_count=len(val_ids),
                   historical_source="历史对比表.csv proposed 列（既有比较表参考值）",
                   metrics=metrics, labels=[run.INT_TO_LABEL[i] for i in range(run.NUM_CLASSES)],
                   f1_per_class=result["f1_per"].tolist(), confusion_matrix=result["cm"].tolist())
    (dest / "复测结果.json").write_text(json.dumps(details, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(details, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["aps", "chassis"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.dataset, torch.device(args.device))
