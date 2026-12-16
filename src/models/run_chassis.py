"""
run_chassis.py
==============
Trains ScaniaFaultModel (task='classification') on the simulated
chassis-fault dataset for 5-class fault type classification.

Usage
-----
python run_chassis.py \
    --train_csv dataset/chassis/brake_system_timeseries_long.csv \
    --save_path checkpoints/chassis_cls_best.pt \
    --device cuda
"""

import argparse
import os
import random
from types import SimpleNamespace as _SNS

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

from src.data.preprocess_chassis import (
    ChassisPreprocessor,
    INPUT_DIM,
    INT_TO_LABEL,
    LABEL_TO_INT,
    NUM_CLASSES,
)
from src.model_pooling import ScaniaFaultModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Utilities
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset
# ─────────────────────────────────────────────────────────────────────────────
class ChassisClsDataset(Dataset):
    """
    Sequence-level fault classification dataset.
    Returns (xb, maskb, label) — one label per sequence.
    """

    def __init__(self, vehicles, preprocessor: ChassisPreprocessor) -> None:
        self.items = []
        for v in vehicles:
            X_np, M_np = preprocessor.build_patches(v["seq"])
            self.items.append((
                torch.from_numpy(X_np),                             # (N, C, P)
                torch.from_numpy(M_np),                             # (N,)
                torch.tensor(v["label_int"], dtype=torch.long),
            ))

    def __len__(self)        -> int:   return len(self.items)
    def __getitem__(self, i) -> tuple: return self.items[i]


def collate_fn(batch):
    X, M, Y = zip(*batch)
    return torch.stack(X).float(), torch.stack(M).long(), torch.stack(Y).long()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Training
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    losses, correct, total = [], 0, 0

    pbar = tqdm(loader, desc=f"Ep {epoch}")
    for xb, maskb, labels in pbar:
        xb, maskb, labels = xb.to(device), maskb.to(device), labels.to(device)

        optimizer.zero_grad()
        out  = model(xb, padding_mask=maskb, raw_x=xb, labels=labels)

        loss_cls   = criterion(out["cls_logits"], labels)
        loss_route = out.get("loss_route", torch.tensor(0.0, device=device))
        loss       = loss_cls + loss_route

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss_cls.item())
        preds    = out["cls_logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        pbar.set_postfix(
            loss=f"{loss_cls.item():.3f}",
            acc=f"{correct / total:.3f}",
        )

    return {"loss": float(np.mean(losses)), "acc": correct / total}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Evaluation
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    for xb, maskb, labels in tqdm(loader, desc="Eval", leave=False):
        xb, maskb = xb.to(device), maskb.to(device)
        out       = model(xb, padding_mask=maskb, raw_x=xb)
        preds     = out["cls_logits"].argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    acc      = float((y_pred == y_true).mean())
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_per   = f1_score(y_true, y_pred, average=None,    zero_division=0)
    cm       = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    return {"acc": acc, "f1_macro": f1_macro, "f1_per": f1_per, "cm": cm}


def print_metrics(metrics, prefix="Val"):
    print(f"[{prefix}] acc={metrics['acc']:.4f}  F1-macro={metrics['f1_macro']:.4f}")
    for i, f1 in enumerate(metrics["f1_per"]):
        print(f"       {INT_TO_LABEL[i]:20s}: F1={f1:.4f}")
    print(f"  Confusion matrix (rows=true, cols=pred):")
    labels = [INT_TO_LABEL[i] for i in range(NUM_CLASSES)]
    header = "  " + "".join(f"{l[:6]:>8}" for l in labels)
    print(header)
    for i, row in enumerate(metrics["cm"]):
        print(f"  {labels[i][:6]:<8}" + "".join(f"{v:>8}" for v in row))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    # ── Load & split ──────────────────────────────────────────────────────────
    print(f"[Data] Loading {args.train_csv} ...")
    df = pd.read_csv(args.train_csv)
    print(f"  rows={len(df)}, sequences={df['sequence_id'].nunique()}")

    all_vids         = sorted(df["sequence_id"].unique())
    tr_vids, va_vids = train_test_split(all_vids, test_size=0.2, random_state=args.seed)
    df_train         = df[df["sequence_id"].isin(tr_vids)]
    df_val           = df[df["sequence_id"].isin(va_vids)]

    # ── Preprocessor ──────────────────────────────────────────────────────────
    preprocessor = ChassisPreprocessor(
        patch_len   = args.patch_len,
        stride      = args.patch_len,
        max_patches = args.max_patches,
    )
    preprocessor.fit(df_train)

    v_train = preprocessor.build_vehicle_sequences(df_train, mode="train")
    v_val   = preprocessor.build_vehicle_sequences(df_val,   mode="val")

    # ── Class-balanced sampler ────────────────────────────────────────────────
    train_labels = np.array([v["label_int"] for v in v_train])
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.float64)
    # weight per sample = 1 / count of its class
    sample_weights = 1.0 / class_counts[train_labels]
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights).double(), len(sample_weights)
    )

    loader_tr  = DataLoader(
        ChassisClsDataset(v_train, preprocessor),
        batch_size=args.batch_size, sampler=sampler,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )
    loader_val = DataLoader(
        ChassisClsDataset(v_val, preprocessor),
        batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    bge_cfg = _SNS(
        model           = args.bge_model,
        pooling         = args.bge_pooling,
        max_len         = args.bge_max_len,
        reprog_heads    = args.reprog_heads,
        reprog_dropout  = args.reprog_dropout,
        idx_459_in_hist = [],
        router_scale    = args.router_scale,
        num_experts     = args.num_experts,
    )
    cfg = _SNS(
        task            = "classification",
        num_classes     = NUM_CLASSES,
        patch_len       = args.patch_len,
        input_channels  = INPUT_DIM,
        d_model         = args.rformer_dim,
        nhead           = args.rformer_head,
        num_layers      = args.rformer_layer,
        bge_cfg         = bge_cfg,
        moe_hidden      = args.moe_hidden,
        moe_out         = args.moe_out,
        moe_layers      = args.moe_layers,
        moe_dropout     = args.moe_dropout,
        lora_r          = args.lora_r,
        lora_alpha      = args.lora_alpha,
        num_experts     = args.num_experts,
        # unused by cls task, kept for model init compat
        loss_consistency_weight = 1.0,
        loss_prob_align_weight  = 0.5,
        loss_feat_align_weight  = 1.0,
        teacher_label_smooth    = 0.1,
    )

    model     = ScaniaFaultModel(cfg).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Train loop ────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    best_f1    = -1.0
    no_improve = 0

    print("\n[Train] Starting ...")
    for epoch in range(1, args.epochs + 1):
        tr_logs = train_one_epoch(model, loader_tr, optimizer, criterion, device, epoch)
        scheduler.step()

        print(f"[Ep {epoch:02d}] loss={tr_logs['loss']:.4f}  train_acc={tr_logs['acc']:.4f}")

        m = evaluate(model, loader_val, device)
        print_metrics(m, prefix=f"Ep{epoch:02d}-Val")

        if m["f1_macro"] > best_f1 + 1e-4:
            best_f1    = m["f1_macro"]
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"  --> New best F1-macro={best_f1:.4f}  saved.")
        else:
            no_improve += 1
            print(f"  --> Patience {no_improve}/{args.patience}")
            if no_improve >= args.patience:
                print("Early stopping.")
                break

    print(f"\n[Done] Best val F1-macro={best_f1:.4f},  ckpt={args.save_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--train_csv",  default="dataset/chassis/brake_system_timeseries_long.csv")
    p.add_argument("--save_path",  default="checkpoints/chassis_cls_best.pt")

    p.add_argument("--epochs",          type=int,   default=30)
    p.add_argument("--batch_size",      type=int,   default=64)
    p.add_argument("--lr",              type=float, default=1e-4)
    p.add_argument("--weight_decay",    type=float, default=1e-2)
    p.add_argument("--num_workers",     type=int,   default=4)
    p.add_argument("--device",          default="cuda")
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--patience",        type=int,   default=10)
    p.add_argument("--label_smoothing", type=float, default=0.1)

    p.add_argument("--patch_len",    type=int, default=8)
    p.add_argument("--max_patches",  type=int, default=32)

    p.add_argument("--rformer_dim",   type=int, default=128)
    p.add_argument("--rformer_head",  type=int, default=4)
    p.add_argument("--rformer_layer", type=int, default=2)

    p.add_argument("--num_experts",   type=int,   default=3)
    p.add_argument("--moe_hidden",    type=int,   default=512)
    p.add_argument("--moe_out",       type=int,   default=128)
    p.add_argument("--moe_layers",    type=int,   default=2)
    p.add_argument("--moe_dropout",   type=float, default=0.1)
    p.add_argument("--lora_r",        type=int,   default=16)
    p.add_argument("--lora_alpha",    type=float, default=32.0)

    p.add_argument("--bge_model",      default="BAAI/bge-m3")
    p.add_argument("--bge_pooling",    default="cls")
    p.add_argument("--bge_max_len",    type=int,   default=256)
    p.add_argument("--reprog_heads",   type=int,   default=4)
    p.add_argument("--reprog_dropout", type=float, default=0.1)
    p.add_argument("--router_scale",   type=float, default=20.0)

    main(p.parse_args())
