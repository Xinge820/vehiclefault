"""
run_baselines.py  —  Scania APS 时间序列模拟数据 baseline 训练脚本
=======================================================================
数据集：由 generate_data.py 生成的 scania_aps_timeseries_long.csv
任务  ：6 类故障分类（normal / leakage_fault / compressor_fault /
         valve_delay_fault / fluctuation_fault / circuit_imbalance_fault）
模型  ：LSTM / Transformer / PatchTST

数据预处理：
  - 特征: [time_s(log1p), Δt(log1p), 14_sensors(StandardScaler)] → INPUT_DIM=16
  - 序列: 截断或左-padding 至 TOTAL_INPUT_LEN=500，PAD_VALUE=-99.0
  - train/val 按 sequence_id 划分（test_size=0.2），保证序列不跨集
  - 类别均衡采样（WeightedRandomSampler）

Usage
-----
python src/baselines/aps/run_baselines.py

python src/baselines/aps/run_baselines.py \
    --train_csv  datasets/aps/scania_aps_timeseries_long.csv \
    --models     lstm,transformer,patchtst \
    --epochs     50  --batch_size 64  --device cuda
"""

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# 常量
# ─────────────────────────────────────────────────────────────────────────────
VID_COL  = "sequence_id"
TIME_COL = "time_s"

# generate_data.py 默认输出的 14 个可观测信号列（不含潜变量）
# 7 APS signals + 7 vehicle dynamics signals
SENSOR_COLS = [
    # APS signals
    "air_pressure_primary_bar",
    "air_pressure_secondary_bar",
    "pressure_build_rate_bar_s",
    "compressor_load",
    "brake_demand",
    "pressure_fluctuation",
    "pressure_diff_bar",
    # Vehicle dynamics signals
    "vehicle_speed_m_s",
    "steering_angle_deg",
    "yaw_rate_deg_s",
    "lateral_acc_m_s2",
    "longitudinal_acc_m_s2",
    "suspension_deflection_front_mm",
    "suspension_deflection_rear_mm",
]

# time_s(log1p) + Δt(log1p) + 14 sensors = 16
INPUT_DIM = len(SENSOR_COLS) + 2

LABEL_TO_INT = {
    "normal":                 0,
    "leakage_fault":          1,
    "compressor_fault":       2,
    "valve_delay_fault":      3,
    "fluctuation_fault":      4,
    "circuit_imbalance_fault":5,
}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
NUM_CLASSES  = len(LABEL_TO_INT)

# Patch 参数 —— 非重叠，每 patch = 10 步（@ 50Hz = 0.2 秒）
# generate_data.py 默认 seq_len=500 → 恰好 50 个 patch，无需裁剪/padding
PATCH_LEN       = 10
STRIDE          = 10
MAX_PATCHES     = 50
PAD_VALUE       = -99.0
TOTAL_INPUT_LEN = (MAX_PATCHES - 1) * STRIDE + PATCH_LEN   # = 500

ALL_MODELS = ["lstm", "transformer", "patchtst"]

_SCRIPT_DIR = Path(__file__).parent


# ─────────────────────────────────────────────────────────────────────────────
# 1. 模型定义
# ─────────────────────────────────────────────────────────────────────────────

class LSTM1D(nn.Module):
    """双层双向 LSTM + 最后隐状态分类。"""

    def __init__(self, in_channels: int, num_classes: int,
                 hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels, hidden_size=hidden,
            num_layers=num_layers, batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x):          # x: (B, T, C)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class _SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class VanillaTransformer(nn.Module):
    """标准 TransformerEncoder + 均值池化 → 分类头。"""

    def __init__(self, in_channels: int, num_classes: int,
                 d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pe         = _SinusoidalPE(d_model)
        enc_layer       = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head    = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pe(x)
        x = self.encoder(x)
        return self.head(x.mean(dim=1))


class PatchTST(nn.Module):
    """
    Channel-Dependent PatchTST for multivariate time-series classification.

    Unlike the original channel-independent design, each patch token contains
    all C channels concatenated: token = (C * patch_len,) -> projected to d_model.
    This lets the Transformer attend to cross-channel relationships within each
    patch, which is critical for faults defined by multi-channel correlations
    (e.g. compressor_load drops while pressure recovery slows, or p1 stable
    while p2 drifts — patterns invisible to channel-independent processing).

    Shape flow:
        x          : (B, T, C)
        unfold     : (B, n_patches, C * patch_len)   -- joint patch tokens
        patch_embed: (B, n_patches, d_model)
        encoder    : (B, n_patches, d_model)
        mean pool  : (B, d_model)
        head       : (B, num_classes)
    """

    def __init__(self, in_channels: int, num_classes: int,
                 seq_len: int = TOTAL_INPUT_LEN,
                 patch_len: int = PATCH_LEN, stride: int = STRIDE,
                 d_model: int = 128, nhead: int = 4,
                 num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.patch_len   = patch_len
        self.stride      = stride
        self.in_channels = in_channels
        self.num_patches = (seq_len - patch_len) // stride + 1

        # Joint patch embedding: all channels in one window -> d_model
        self.patch_embed = nn.Linear(in_channels * patch_len, d_model)
        self.pos_embed   = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm    = nn.LayerNorm(d_model)
        self.head    = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):          # x: (B, T, C)
        B, T, C = x.shape
        # unfold dim=1 (time axis) -> (B, n_patches, C, patch_len)
        x = x.unfold(1, self.patch_len, self.stride)      # (B, P, C, patch_len)
        # rearrange to joint token: (B, P, patch_len, C) -> (B, P, patch_len*C)
        x = x.permute(0, 1, 3, 2).reshape(B, self.num_patches, self.patch_len * C)
        x = self.patch_embed(x) + self.pos_embed           # (B, P, d_model)
        x = self.norm(self.encoder(x).mean(dim=1))         # (B, d_model)
        return self.head(x)


def build_model(name: str) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        return LSTM1D(INPUT_DIM, NUM_CLASSES)
    # 修复了这里的缩进错误
    if name in ("transformer", "tf"):
        return VanillaTransformer(INPUT_DIM, NUM_CLASSES)
    if name in ("patchtst", "patch_tst"):
        return PatchTST(INPUT_DIM, NUM_CLASSES, seq_len=TOTAL_INPUT_LEN,
                        patch_len=PATCH_LEN, stride=STRIDE)
    raise ValueError(f"Unknown model '{name}'. Choose from: {ALL_MODELS}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. 数据预处理
# ─────────────────────────────────────────────────────────────────────────────

def load_and_split(csv_path: str, test_size: float = 0.2, seed: int = 42):
    """
    读取 generate_data.py 生成的长表 CSV，按 sequence_id 划分 train/val。

    特征工程：
      1. time_s  → log1p
      2. Δt      → log1p，序列边界重置为 0
      3. 7 sensors → StandardScaler（仅 fit 于训练集）

    序列对齐（与 ChassisPreprocessor 风格一致）：
      - 短于 TOTAL_INPUT_LEN：左侧填充 PAD_VALUE
      - 长于 TOTAL_INPUT_LEN：保留最后 TOTAL_INPUT_LEN 步

    返回 (v_train, v_val)，每条记录 dict: {seq: (T, INPUT_DIM), label: int}
    """
    df = pd.read_csv(csv_path)
    print(f"[Data] {len(df):,} rows, {df[VID_COL].nunique()} sequences, "
          f"{df['label'].nunique()} classes")

    all_vids         = sorted(df[VID_COL].unique())
    tr_vids, va_vids = train_test_split(all_vids, test_size=test_size, random_state=seed)
    df_tr = df[df[VID_COL].isin(tr_vids)]
    df_va = df[df[VID_COL].isin(va_vids)]

    # StandardScaler fit 仅在训练集上
    scaler = StandardScaler()
    scaler.fit(df_tr[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32))

    def build_features(subset: pd.DataFrame):
        subset = subset.sort_values([VID_COL, TIME_COL]).reset_index(drop=True)

        sensor_scaled = scaler.transform(
            subset[SENSOR_COLS].fillna(0.0).to_numpy(dtype=np.float32)
        )
        time_vals = subset[TIME_COL].to_numpy(dtype=np.float32)
        time_np   = np.log1p(time_vals).reshape(-1, 1)

        delta_t = np.zeros((len(time_vals), 1), dtype=np.float32)
        if len(time_vals) > 1:
            delta_t[1:, 0] = time_vals[1:] - time_vals[:-1]
            vids    = subset[VID_COL].to_numpy()
            new_seq = np.concatenate(([True], vids[1:] != vids[:-1]))
            delta_t[new_seq, 0] = 0.0
        delta_t = np.log1p(np.clip(delta_t, 0.0, None))

        feat = np.concatenate([time_np, delta_t, sensor_scaled], axis=1).astype(np.float32)
        return feat, subset

    def to_sequences(subset: pd.DataFrame):
        feat_all, subset_sorted = build_features(subset)
        records = []
        for vid, grp in subset_sorted.groupby(VID_COL, sort=False):
            rows    = grp.index.to_numpy()
            raw_seq = feat_all[rows]                  # (T_real, INPUT_DIM)
            T_real  = raw_seq.shape[0]

            padded = np.full((TOTAL_INPUT_LEN, INPUT_DIM), PAD_VALUE, dtype=np.float32)
            if T_real >= TOTAL_INPUT_LEN:
                padded[:] = raw_seq[-TOTAL_INPUT_LEN:]
            else:
                padded[-T_real:] = raw_seq

            lbl_str   = str(grp["label"].iloc[0])
            label_int = LABEL_TO_INT.get(lbl_str, 0)
            records.append({"seq": padded, "label": label_int})
        return records

    v_train = to_sequences(df_tr)
    v_val   = to_sequences(df_va)

    for name, records in [("train", v_train), ("val", v_val)]:
        counts = np.bincount([r["label"] for r in records], minlength=NUM_CLASSES)
        dist   = "  ".join(f"{INT_TO_LABEL[i]}:{counts[i]}" for i in range(NUM_CLASSES))
        print(f"[{name}] n={len(records)}  {dist}")

    return v_train, v_val


# ─────────────────────────────────────────────────────────────────────────────
# 3. Dataset & DataLoader
# ─────────────────────────────────────────────────────────────────────────────

class APSSeqDataset(Dataset):
    def __init__(self, records):
        self.items = [
            (torch.from_numpy(r["seq"]), torch.tensor(r["label"], dtype=torch.long))
            for r in records
        ]

    def __len__(self)        -> int:   return len(self.items)
    def __getitem__(self, i) -> tuple: return self.items[i]


def make_loaders(v_train, v_val, batch_size: int, num_workers: int):
    labels       = np.array([r["label"] for r in v_train])
    class_counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    sample_w     = 1.0 / class_counts[labels]
    sampler      = WeightedRandomSampler(torch.from_numpy(sample_w).double(), len(sample_w))

    loader_tr = DataLoader(APSSeqDataset(v_train),
                           batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    loader_va = DataLoader(APSSeqDataset(v_val),
                           batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loader_tr, loader_va


# ─────────────────────────────────────────────────────────────────────────────
# 4. 训练 & 评估
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in tqdm(loader, desc="Train", leave=False):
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
    y_pred   = np.concatenate(all_pred)
    y_true   = np.concatenate(all_true)
    acc      = float((y_pred == y_true).mean())
    f1_macro = f1_score(y_true, y_pred, average="macro",  zero_division=0)
    f1_per   = f1_score(y_true, y_pred, average=None,     zero_division=0)
    cm       = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    return acc, f1_macro, f1_per, cm


def print_results(model_name, acc, f1_macro, f1_per, cm):
    w = max(len(lb) for lb in INT_TO_LABEL.values()) + 2
    print(f"\n{'─'*60}")
    print(f"  [{model_name}]  Acc={acc:.4f}   F1-macro={f1_macro:.4f}")
    for i, f1 in enumerate(f1_per):
        print(f"    {INT_TO_LABEL[i]:<{w}}  F1={f1:.4f}")
    print("  Confusion matrix (rows=true, cols=pred):")
    short = [INT_TO_LABEL[i][:5] for i in range(NUM_CLASSES)]
    print("  " + "".join(f"{s:>8}" for s in short))
    for i, row in enumerate(cm):
        print(f"  {short[i]:<6}" + "".join(f"{v:>8}" for v in row))
    print(f"{'─'*60}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. 单模型训练流程
# ─────────────────────────────────────────────────────────────────────────────

def run_one_model(model_name, v_train, v_val, args, device):
    print(f"\n{'='*60}")
    print(f"  Training: {model_name.upper()}")
    print(f"{'='*60}")

    loader_tr, loader_va = make_loaders(v_train, v_val, args.batch_size, args.num_workers)
    model     = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1, best_state, no_improve = -1.0, None, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, loader_tr, optimizer, criterion, device)
        scheduler.step()
        acc, f1_macro, _, _ = evaluate(model, loader_va, device)
        print(f"  Ep {epoch:03d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f}"
              f" | val_acc={acc:.4f} F1={f1_macro:.4f}")

        if f1_macro > best_f1 + 1e-4:
            best_f1    = f1_macro
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    model.to(device)
    acc, f1_macro, f1_per, cm = evaluate(model, loader_va, device)
    print_results(model_name.upper(), acc, f1_macro, f1_per, cm)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"aps_{model_name}_best.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"  Saved → {ckpt_path}")

    return {"model": model_name, "acc": acc, "f1_macro": f1_macro, "f1_per": f1_per.tolist()}


# ─────────────────────────────────────────────────────────────────────────────
# 6. 汇总
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(results):
    print(f"\n{'='*60}")
    print("  BASELINE SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<20} {'Acc':>8} {'F1-macro':>10}")
    print(f"  {'-'*40}")
    for r in results:
        print(f"  {r['model'].upper():<20} {r['acc']:>8.4f} {r['f1_macro']:>10.4f}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. 工具
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[INPUT_DIM] {INPUT_DIM}  [NUM_CLASSES] {NUM_CLASSES}  "
          f"[TOTAL_INPUT_LEN] {TOTAL_INPUT_LEN}  "
          f"[PATCH] len={PATCH_LEN} stride={STRIDE} n_patches={MAX_PATCHES}")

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
    _default_csv = str(_SCRIPT_DIR / "dataset" / "scania_aps_timeseries_long.csv")

    p = argparse.ArgumentParser(description="Scania APS baseline 训练")
    p.add_argument("--train_csv",        default=_default_csv)
    p.add_argument("--models",           default="lstm,transformer,patchtst",
                   help="逗号分隔，可选: lstm, transformer, patchtst")
    p.add_argument("--ckpt_dir",         default=str(_SCRIPT_DIR / "checkpoints"))

    p.add_argument("--epochs",           type=int,   default=50)
    p.add_argument("--batch_size",       type=int,   default=64)
    p.add_argument("--lr",               type=float, default=1e-4)
    p.add_argument("--weight_decay",     type=float, default=1e-2)
    p.add_argument("--label_smoothing",  type=float, default=0.1)
    p.add_argument("--patience",         type=int,   default=10)
    p.add_argument("--num_workers",      type=int,   default=4)
    p.add_argument("--device",           default="cuda")
    p.add_argument("--seed",             type=int,   default=42)

    main(p.parse_args())