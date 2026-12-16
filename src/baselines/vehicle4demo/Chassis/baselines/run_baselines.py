"""
baselines/run_baselines.py
==========================
在模拟底盘故障数据集上训练 LSTM / CNN / Transformer / PatchTST 四个 baseline。

数据预处理与 run_chassis.py / ChassisPreprocessor 完全对齐：
  - 特征: [time_s(log1p), Δt(log1p), 10_sensors(StandardScaler)] → INPUT_DIM=12
  - 序列: 截断或左-padding 至 TOTAL_INPUT_LEN=(max_patches-1)*stride+patch_len=256
  - PAD_VALUE = -99.0（与主模型保持一致）
  - train/val 划分: 按 sequence_id 划分，test_size=0.2, seed 一致
  - 超参数: lr, batch_size, patience, label_smoothing 与 run_chassis.py 默认值一致

Usage
-----
# 训练全部 baseline
python baselines/run_baselines.py \\
    --train_csv ./dataset/chassis/brake_system_timeseries_long.csv

# 只训练 PatchTST
python baselines/run_baselines.py --models patchtst \\
    --train_csv ./dataset/chassis/brake_system_timeseries_long.csv
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

try:
    from .models import build_model
except ImportError:
    from models import build_model

# ─────────────────────────────────────────────────────────────────────────────
# 常量 —— 与 ChassisPreprocessor / run_chassis.py 完全一致
# ─────────────────────────────────────────────────────────────────────────────
VID_COL  = "sequence_id"
TIME_COL = "time_s"

SENSOR_COLS = [
    "speed_m_s", "steering_angle_deg", "yaw_rate_deg_s",
    "acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2",
    "brake_pressure", "bearing_vibration",
    "deflection_front_mm", "deflection_rear_mm",
]

# time_s + Δt + 10 sensors = 12，与 INPUT_DIM 一致
INPUT_DIM = len(SENSOR_COLS) + 2

LABEL_TO_INT = {
    "normal": 0, "steering_fault": 1, "suspension_fault": 2,
    "bearing_fault": 3, "brake_fault": 4,
}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
NUM_CLASSES  = len(LABEL_TO_INT)
ALL_MODELS   = ["lstm", "gru", "cnn", "transformer", "patchtst"]

# Patch 参数 —— 与 run_chassis.py 默认值一致
PATCH_LEN       = 8
STRIDE          = 8
MAX_PATCHES     = 32
PAD_VALUE       = -99.0
TOTAL_INPUT_LEN = (MAX_PATCHES - 1) * STRIDE + PATCH_LEN   # 256


# ─────────────────────────────────────────────────────────────────────────────
# 1. 数据预处理 —— 完全复刻 ChassisPreprocessor 的逻辑
# ─────────────────────────────────────────────────────────────────────────────
def load_and_split(csv_path: str, test_size: float = 0.2, seed: int = 42):
    """
    读取长表 CSV，按 sequence_id 划分 train/val。

    特征工程与 ChassisPreprocessor._build_features 完全相同:
      1. time_s  → log1p
      2. Δt      → log1p，序列边界处重置为 0
      3. sensors → StandardScaler（仅用训练集 fit）

    序列构建与 ChassisPreprocessor._sequence_to_patches 完全相同:
      - 序列短于 TOTAL_INPUT_LEN: 左侧填充 PAD_VALUE
      - 序列长于 TOTAL_INPUT_LEN: 取最后 TOTAL_INPUT_LEN 步

    返回 (v_train, v_val)，每条记录是 dict:
        seq   : (TOTAL_INPUT_LEN, INPUT_DIM) float32
        label : int
    """
    df = pd.read_csv(csv_path)
    print(f"[Data] {len(df)} rows, {df[VID_COL].nunique()} sequences")

    # 按 sequence_id 划分（避免同一序列跨 train/val 泄露）
    all_vids         = sorted(df[VID_COL].unique())
    tr_vids, va_vids = train_test_split(all_vids, test_size=test_size, random_state=seed)
    df_tr = df[df[VID_COL].isin(tr_vids)]
    df_va = df[df[VID_COL].isin(va_vids)]

    # StandardScaler 仅在训练集上 fit（与 ChassisPreprocessor.fit 一致）
    scaler = StandardScaler()
    scaler.fit(df_tr[SENSOR_COLS].fillna(0.0).values.astype(np.float32))

    def build_feature_matrix(subset: pd.DataFrame):
        """
        复刻 ChassisPreprocessor._build_features。
        返回 (feat_all, subset_sorted)。
        """
        subset = subset.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

        # Sensors — StandardScaler
        sensor_scaled = scaler.transform(
            subset[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        )

        # time_s — log1p
        time_vals = subset[TIME_COL].to_numpy(dtype=np.float32)
        time_np   = np.log1p(time_vals).reshape(-1, 1)

        # Δt — log1p，序列边界重置为 0
        delta_t = np.zeros((len(time_vals), 1), dtype=np.float32)
        if len(time_vals) > 1:
            delta_t[1:, 0] = time_vals[1:] - time_vals[:-1]
            vids    = subset[VID_COL].to_numpy()
            new_seq = np.concatenate(([True], vids[1:] != vids[:-1]))
            delta_t[new_seq, 0] = 0.0
        delta_t = np.log1p(np.clip(delta_t, 0.0, None))

        # [time | Δt | sensors] → (N_rows, INPUT_DIM=12)
        feat = np.concatenate([time_np, delta_t, sensor_scaled], axis=1).astype(np.float32)
        return feat, subset

    def to_sequences(subset: pd.DataFrame):
        """
        将特征矩阵切分为 per-sequence 的记录列表。
        序列的 padding/truncation 逻辑完全复刻
        ChassisPreprocessor._sequence_to_patches 中对 padded 数组的处理。
        """
        feat_all, subset_sorted = build_feature_matrix(subset)
        records = []

        for vid, grp in subset_sorted.groupby(VID_COL, sort=False):
            rows    = grp.index.to_numpy()
            raw_seq = feat_all[rows]           # (T_real, INPUT_DIM)
            T_real  = raw_seq.shape[0]

            # 与 ChassisPreprocessor 完全一致的 padding 策略
            padded = np.full((TOTAL_INPUT_LEN, INPUT_DIM), PAD_VALUE, dtype=np.float32)
            if T_real >= TOTAL_INPUT_LEN:
                padded[:] = raw_seq[-TOTAL_INPUT_LEN:]  # 取最后 256 步
            else:
                padded[-T_real:] = raw_seq              # 左侧 padding

            lbl_str   = str(grp["label"].iloc[0])
            label_int = LABEL_TO_INT.get(lbl_str, 0)
            records.append({"seq": padded, "label": label_int})

        return records

    v_train = to_sequences(df_tr)
    v_val   = to_sequences(df_va)

    # 打印各类别分布（与 ChassisPreprocessor.build_vehicle_sequences 风格一致）
    for name, records in [("train", v_train), ("val", v_val)]:
        counts = np.bincount([r["label"] for r in records], minlength=NUM_CLASSES)
        print(
            f"[{name}] n={len(records)}  "
            + "  ".join(f"{INT_TO_LABEL[i]}:{counts[i]}" for i in range(NUM_CLASSES))
        )

    return v_train, v_val


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset & DataLoader
# ─────────────────────────────────────────────────────────────────────────────
class ChassisSeqDataset(Dataset):
    """每条序列 (TOTAL_INPUT_LEN, INPUT_DIM) 作为一个样本。"""

    def __init__(self, records):
        self.items = [
            (torch.from_numpy(r["seq"]), torch.tensor(r["label"], dtype=torch.long))
            for r in records
        ]

    def __len__(self)        -> int:   return len(self.items)
    def __getitem__(self, i) -> tuple: return self.items[i]


def make_loaders(v_train, v_val, batch_size: int, num_workers: int):
    # 类别均衡采样（与 run_chassis.py 一致）
    labels        = np.array([r["label"] for r in v_train])
    class_counts  = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    sample_w      = 1.0 / class_counts[labels]
    sampler       = WeightedRandomSampler(
        torch.from_numpy(sample_w).double(), len(sample_w)
    )

    loader_tr = DataLoader(
        ChassisSeqDataset(v_train),
        batch_size=batch_size, sampler=sampler, num_workers=num_workers,
    )
    loader_va = DataLoader(
        ChassisSeqDataset(v_val),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    return loader_tr, loader_va


# ─────────────────────────────────────────────────────────────────────────────
# 3. 训练 & 评估
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_true = [], []

    for x, y in loader:
        logits = model(x.to(device))
        all_pred.append(logits.argmax(1).cpu().numpy())
        all_true.append(y.numpy())

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    acc      = float((y_pred == y_true).mean())
    f1_macro = f1_score(y_true, y_pred, average="macro",  zero_division=0)
    f1_per   = f1_score(y_true, y_pred, average=None,     zero_division=0)
    cm       = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    return acc, f1_macro, f1_per, cm


def print_results(model_name, acc, f1_macro, f1_per, cm):
    print(f"\n{'─'*55}")
    print(f"  [{model_name}]  acc={acc:.4f}   F1-macro={f1_macro:.4f}")
    for i, f1 in enumerate(f1_per):
        print(f"    {INT_TO_LABEL[i]:20s}  F1={f1:.4f}")
    print("  Confusion matrix (rows=true, cols=pred):")
    header = "  " + "".join(f"{INT_TO_LABEL[i][:6]:>9}" for i in range(NUM_CLASSES))
    print(header)
    for i, row in enumerate(cm):
        print(f"  {INT_TO_LABEL[i][:6]:<7}" + "".join(f"{v:>9}" for v in row))
    print(f"{'─'*55}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. 单模型训练流程
# ─────────────────────────────────────────────────────────────────────────────
def run_one_model(model_name, v_train, v_val, args, device):
    print(f"\n{'='*55}")
    print(f"  Training: {model_name.upper()}")
    print(f"{'='*55}")

    loader_tr, loader_va = make_loaders(v_train, v_val, args.batch_size, args.num_workers)

    model = build_model(
        model_name, INPUT_DIM, NUM_CLASSES, seq_len=TOTAL_INPUT_LEN
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1, best_state, no_improve = -1.0, None, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, loader_tr, optimizer, criterion, device)
        scheduler.step()

        acc, f1_macro, f1_per, cm = evaluate(model, loader_va, device)
        print(
            f"  Ep {epoch:02d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f}"
            f" | val_acc={acc:.4f} F1={f1_macro:.4f}"
        )

        if f1_macro > best_f1 + 1e-4:
            best_f1    = f1_macro
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

    # Load best checkpoint & final eval
    model.load_state_dict(best_state)
    model.to(device)
    acc, f1_macro, f1_per, cm = evaluate(model, loader_va, device)
    print_results(model_name.upper(), acc, f1_macro, f1_per, cm)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{model_name}_best.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"  Saved → {ckpt_path}")

    return {"model": model_name, "acc": acc, "f1_macro": f1_macro, "f1_per": f1_per.tolist()}


# ─────────────────────────────────────────────────────────────────────────────
# 5. 汇总对比表
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(results):
    print(f"\n{'='*55}")
    print("  BASELINE SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Model':<20} {'Acc':>8} {'F1-macro':>10}")
    print(f"  {'-'*38}")
    for r in results:
        print(f"  {r['model'].upper():<20} {r['acc']:>8.4f} {r['f1_macro']:>10.4f}")
    print(f"{'='*55}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    v_train, v_val = load_and_split(args.train_csv, test_size=0.2, seed=args.seed)

    models_to_run = [m.strip().lower() for m in args.models.split(",")]
    for m in models_to_run:
        if m not in ALL_MODELS:
            raise ValueError(f"Unknown model '{m}'. Choose from: {ALL_MODELS}")

    results = []
    for model_name in models_to_run:
        r = run_one_model(model_name, v_train, v_val, args, device)
        results.append(r)

    if len(results) > 1:
        print_summary(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--train_csv",
        default="./dataset/chassis/brake_system_timeseries_long.csv",
        help="长表 CSV 路径",
    )
    p.add_argument(
        "--models", default="lstm,cnn,transformer,patchtst",
        help="逗号分隔，可选: lstm, cnn, transformer, patchtst",
    )
    p.add_argument("--ckpt_dir",        default="checkpoints", help="模型保存目录")
    # 超参数默认值与 run_chassis.py 完全一致
    p.add_argument("--epochs",          type=int,   default=30)
    p.add_argument("--batch_size",      type=int,   default=64)
    p.add_argument("--lr",              type=float, default=1e-4)
    p.add_argument("--weight_decay",    type=float, default=1e-2)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--patience",        type=int,   default=10)
    p.add_argument("--num_workers",     type=int,   default=4)
    p.add_argument("--device",          default="cuda")
    p.add_argument("--seed",            type=int,   default=42)

    main(p.parse_args())
