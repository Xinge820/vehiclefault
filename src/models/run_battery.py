"""
run_battery.py
==============
Trains ScaniaFaultModel (task='rul') on the NASA BatteryAgingARC-FY08Q4
dataset for remaining useful life (RUL) prediction.

Evaluation protocol: Leave-One-Battery-Out cross-validation (LOO-CV).
  4 batteries × (train on 3, test on 1) → 4 folds → averaged MAE/RMSE/R².

The data pipeline (BatteryPreprocessor) and evaluation metrics must stay
consistent with Battery/train_battery_models.py baselines.

Usage
-----
python run_battery.py \\
    --seq_dir    ./dataset/battery/sequences \\
    --save_dir   checkpoints \\
    --device     cuda
"""

import argparse
import os
import random
from types import SimpleNamespace as _SNS

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch import optim
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.data.preprocess_battery import (
    BatteryPreprocessor,
    INPUT_DIM,
    BATTERY_IDS,
    MAX_PATCHES,
    PATCH_LEN,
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = float(np.abs(y_true - y_pred).mean())
    rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
    r2   = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset
# ─────────────────────────────────────────────────────────────────────────────
class BatteryRULDataset(Dataset):
    """
    Each item: (patches, mask, rul_norm, rul_raw)
      patches  : (MAX_PATCHES, INPUT_DIM, PATCH_LEN)  float32
      mask     : (MAX_PATCHES,)                        int64
      rul_norm : scalar float32  — normalised [0,1], used for training loss
      rul_raw  : scalar float32  — original cycle count, used for evaluation
    """

    def __init__(self, records: list) -> None:
        self.items = [
            (
                torch.from_numpy(r["patches"]),
                torch.from_numpy(r["mask"]),
                torch.tensor(r["rul_norm"], dtype=torch.float32),
                torch.tensor(r["rul_raw"],  dtype=torch.float32),
            )
            for r in records
        ]

    def __len__(self)        -> int:   return len(self.items)
    def __getitem__(self, i) -> tuple: return self.items[i]


def collate_fn(batch):
    X, M, Y_norm, Y_raw = zip(*batch)
    return (torch.stack(X).float(), torch.stack(M).long(),
            torch.stack(Y_norm).float(), torch.stack(Y_raw).float())


# ─────────────────────────────────────────────────────────────────────────────
# 3. Training
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    losses, total = [], 0

    pbar = tqdm(loader, desc=f"Ep {epoch}", leave=False)
    for xb, maskb, rul_norm, _rul_raw in pbar:   # _rul_raw only needed for eval
        xb, maskb, rul_norm = xb.to(device), maskb.to(device), rul_norm.to(device)

        optimizer.zero_grad()
        # Pass rul_norm as labels → teacher routing in BatteryHybridBGEEncoder
        out = model(xb, padding_mask=maskb, raw_x=xb, labels=rul_norm)

        loss_rul   = criterion(out["rul"], rul_norm)
        loss_route = out.get("loss_route", torch.tensor(0.0, device=device))
        loss       = loss_rul + loss_route

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss_rul.item())
        total += rul_norm.size(0)
        pbar.set_postfix(loss=f"{loss_rul.item():.4f}")

    return float(np.mean(losses))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Evaluation
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device, rul_max: float) -> dict:
    """
    Evaluate in original (denormalised) RUL scale.
    y_true = rul_raw (原始放电循环数，不经过 clip)，与 train_battery_models.py 对齐。
    y_pred = model_output * rul_max（反归一化）。
    """
    model.eval()
    all_pred, all_true = [], []

    for xb, maskb, rul_norm, rul_raw in tqdm(loader, desc="Eval", leave=False):
        xb, maskb = xb.to(device), maskb.to(device)
        out = model(xb, padding_mask=maskb, raw_x=xb)   # labels=None at inference
        pred_norm = out["rul"].cpu().numpy()
        all_pred.append(pred_norm * rul_max)             # 反归一化预测值
        all_true.append(rul_raw.numpy())                 # 直接用原始 RUL，不 clip

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    return compute_metrics(y_true, y_pred)


def print_metrics(metrics: dict, prefix: str = "Val") -> None:
    print(f"[{prefix}] MAE={metrics['MAE']:.3f}  RMSE={metrics['RMSE']:.3f}  R²={metrics['R2']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Build model
# ─────────────────────────────────────────────────────────────────────────────
def build_model(args, device) -> ScaniaFaultModel:
    """Build ScaniaFaultModel with BatteryHybridBGEEncoder for task='rul'."""
    from src.modules.bge_m3Encoder_battery import BatteryHybridBGEEncoder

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
        task            = "rul",
        num_classes     = 0,           # unused for rul task
        num_surv_bins   = 0,           # unused for rul task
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
        loss_consistency_weight = 1.0,
        loss_prob_align_weight  = 0.5,
        loss_feat_align_weight  = 1.0,
        teacher_label_smooth    = 0.1,
        # 注入 battery 专用编码器，覆盖 model_pooling.py 中的默认 ChassisEncoder
        encoder_cls             = BatteryHybridBGEEncoder,
    )
    model = ScaniaFaultModel(cfg).to(device)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 6. Single-fold training
# ─────────────────────────────────────────────────────────────────────────────
def run_one_fold(fold: dict, args, device) -> dict:
    test_bid = fold["test_battery"]
    rul_max  = fold["rul_max"]

    print(f"\n{'='*60}")
    print(f"  LOO Fold: test_battery = {test_bid}  (rul_max={rul_max:.1f})")
    print(f"{'='*60}")

    loader_tr = DataLoader(
        BatteryRULDataset(fold["train"]),
        batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )
    loader_va = DataLoader(
        BatteryRULDataset(fold["test"]),
        batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )

    model     = build_model(args, device)
    criterion = nn.HuberLoss(delta=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_rmse   = float("inf")
    best_state  = None
    no_improve  = 0
    save_path   = os.path.join(args.save_dir, f"battery_rul_{test_bid}.pt")

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, loader_tr, optimizer, criterion, device, epoch)
        scheduler.step()

        m = evaluate(model, loader_va, device, rul_max)
        print(
            f"  Ep {epoch:03d} | tr_loss={tr_loss:.5f} | "
            f"MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  R²={m['R2']:.4f}"
        )

        if m["RMSE"] < best_rmse - 0.001:
            best_rmse  = m["RMSE"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            torch.save(best_state, save_path)
            print(f"  --> New best RMSE={best_rmse:.3f}  saved → {save_path}")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

    # Final evaluation with best checkpoint
    model.load_state_dict(best_state)
    model.to(device)
    final_m = evaluate(model, loader_va, device, rul_max)
    print_metrics(final_m, prefix=f"Final [{test_bid}]")

    return {"test_battery": test_bid, **final_m}


# ─────────────────────────────────────────────────────────────────────────────
# 7. LOO-CV summary
# ─────────────────────────────────────────────────────────────────────────────
def print_loo_summary(results: list) -> None:
    print(f"\n{'='*60}")
    print("  LOO-CV SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Battery':<10} {'MAE':>8} {'RMSE':>8} {'R2':>10}")
    print(f"  {'-'*38}")
    for r in results:
        print(f"  {r['test_battery']:<10} {r['MAE']:>8.3f} {r['RMSE']:>8.3f} {r['R2']:>10.4f}")
    maes  = [r["MAE"]  for r in results]
    rmses = [r["RMSE"] for r in results]
    r2s   = [r["R2"]   for r in results]
    print(f"  {'-'*38}")
    print(f"  {'Mean':<10} {np.mean(maes):>8.3f} {np.mean(rmses):>8.3f} {np.mean(r2s):>10.4f}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    print(f"[Device] {device}")

    # Load & build LOO folds
    preprocessor = BatteryPreprocessor(
        window_size = args.window_size,
        patch_len   = args.patch_len,
        stride      = args.patch_len,   # non-overlapping
    )
    folds = preprocessor.build_loo_folds(args.seq_dir)

    os.makedirs(args.save_dir, exist_ok=True)

    # Select folds to run
    test_bids = [b.strip() for b in args.test_batteries.split(",")]
    folds = [f for f in folds if f["test_battery"] in test_bids]

    results = []
    for fold in folds:
        r = run_one_fold(fold, args, device)
        results.append(r)

    if len(results) > 1:
        print_loo_summary(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--seq_dir",
                   default="./dataset/battery/sequences")
    p.add_argument("--save_dir",  default="checkpoints")
    p.add_argument("--test_batteries", default="B0005,B0006,B0007,B0018",
                   help="Comma-separated list of battery IDs to test")

    p.add_argument("--window_size",  type=int,   default=30)
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers",  type=int,   default=2)
    p.add_argument("--device",       default="cuda")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--patience",     type=int,   default=15)

    p.add_argument("--patch_len",    type=int,   default=5)

    p.add_argument("--rformer_dim",   type=int,   default=128)
    p.add_argument("--rformer_head",  type=int,   default=4)
    p.add_argument("--rformer_layer", type=int,   default=2)

    p.add_argument("--num_experts",   type=int,   default=3)
    p.add_argument("--moe_hidden",    type=int,   default=256)
    p.add_argument("--moe_out",       type=int,   default=128)
    p.add_argument("--moe_layers",    type=int,   default=2)
    p.add_argument("--moe_dropout",   type=float, default=0.1)
    p.add_argument("--lora_r",        type=int,   default=16)
    p.add_argument("--lora_alpha",    type=float, default=32.0)

    p.add_argument("--bge_model",      default="./BAAI__bge-m3_hf")
    p.add_argument("--bge_pooling",    default="cls")
    p.add_argument("--bge_max_len",    type=int,   default=256)
    p.add_argument("--reprog_heads",   type=int,   default=4)
    p.add_argument("--reprog_dropout", type=float, default=0.1)
    p.add_argument("--router_scale",   type=float, default=5.0)

    main(p.parse_args())
