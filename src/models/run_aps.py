"""
run_aps.py
==========
Trains ScaniaFaultModel (task='classification') on the simulated
Scania APS (Air Pressure System) time-series dataset for 6-class
fault classification:

    0  normal
    1  leakage_fault
    2  compressor_fault
    3  valve_delay_fault
    4  fluctuation_fault
    5  circuit_imbalance_fault

Dataset:  generate_data.py -> scania_aps_timeseries_long.csv
Encoder:  APSHybridBGEEncoder (6 experts, APS-specific semantic texts)

Accuracy improvements
---------------------
1. Feature engineering  : 8 derived temporal features (EMA slope, rolling std,
                          cumulative drift, brake×diff interaction) appended to
                          each time-step → INPUT_DIM 16→24
2. SWA                  : Stochastic Weight Averaging from epoch swa_start_frac
                          onwards; converges to flatter, more generalizable minima
3. TTA                  : Test-Time Augmentation — n_tta noisy forward passes
                          averaged at inference → reduces prediction variance

Usage
-----
python run_aps.py \\
    --train_csv  ./dataset/aps/scania_aps_timeseries_long.csv \\
    --save_path  checkpoints/aps_cls_best.pt \\
    --device     cuda
"""

import argparse
import math
import os
import random
from types import SimpleNamespace as _SNS

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import optim
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

from src.data.preprocess_aps import (
    APSPreprocessor,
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

class FocalLoss(nn.Module):
    """
    Focal loss with label smoothing for multi-class classification.

    Upweights hard/misclassified samples (gamma > 0) and smooths targets to
    prevent over-confidence. Typically gamma=2 gives the best results.
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.05,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.gamma           = gamma
        self.label_smoothing = label_smoothing
        self.num_classes     = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Smooth one-hot targets
        with torch.no_grad():
            smooth = self.label_smoothing / max(self.num_classes - 1, 1)
            y_soft = torch.full_like(logits, smooth)
            y_soft.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_p  = F.log_softmax(logits, dim=-1)
        p      = log_p.exp()
        # Effective probability of the smoothed true class
        p_t    = (y_soft * p).sum(dim=-1)
        ce     = -(y_soft * log_p).sum(dim=-1)
        weight = (1.0 - p_t) ** self.gamma
        return (weight * ce).mean()


def get_cosine_schedule_with_warmup(
    optimizer, warmup_epochs: int, total_epochs: int
):
    """Linear warmup for `warmup_epochs`, then cosine decay to 0."""
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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
class APSClsDataset(Dataset):
    """
    Sequence-level APS fault classification dataset.
    Returns (xb, maskb, label) — one label per sequence.

    Augmentations (train only, augment=True):
      - Sensor noise    : Gaussian noise on channels 2+ (skip time_s/Δt at 0,1)
      - Temporal jitter : roll patches ±1-2 along time axis
      - Patch dropout   : randomly mask 1-3 valid patches (SpecAugment-style)
      - Scale jitter    : multiplicative factor [0.92, 1.08] on sensor channels
    """

    def __init__(self, sequences, preprocessor: APSPreprocessor,
                 augment: bool = False) -> None:
        self.augment = augment
        self.items   = []
        for v in sequences:
            X_np, M_np = preprocessor.build_patches(v["seq"])
            self.items.append((
                torch.from_numpy(X_np),                          # (N, C, P)
                torch.from_numpy(M_np),                          # (N,)
                torch.tensor(v["label_int"], dtype=torch.long),
            ))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i) -> tuple:
        x, m, y = self.items[i]
        if not self.augment:
            return x, m, y

        x = x.clone()
        m = m.clone()

        # 1. Sensor noise (channels 2+ only; leave time_s/Δt intact)
        if torch.rand(1).item() < 0.6:
            noise = torch.randn_like(x[:, 2:, :]) * 0.03
            x[:, 2:, :] += noise

        # 2. Scale jitter on sensor channels
        if torch.rand(1).item() < 0.4:
            scale = 0.92 + 0.16 * torch.rand(1).item()   # uniform [0.92, 1.08]
            x[:, 2:, :] *= scale

        # 3. Temporal jitter: roll patches along time axis
        if torch.rand(1).item() < 0.35:
            shift = int(torch.randint(-2, 3, (1,)).item())
            if shift != 0:
                x = torch.roll(x, shift, dims=0)
                m = torch.roll(m, shift, dims=0)
                # Zero out patches that rolled in from "outside" the sequence
                if shift > 0:
                    x[:shift].zero_();  m[:shift] = 0
                else:
                    x[shift:].zero_();  m[shift:] = 0

        # 4. Patch dropout: randomly mask 1-3 valid patches
        if torch.rand(1).item() < 0.4:
            valid_idx = m.nonzero(as_tuple=True)[0]
            if valid_idx.numel() > 4:
                n_drop   = int(torch.randint(1, min(4, valid_idx.numel() // 3 + 1), (1,)).item())
                perm     = torch.randperm(valid_idx.numel())[:n_drop]
                drop_idx = valid_idx[perm]
                x[drop_idx].zero_()
                m[drop_idx] = 0

        return x, m, y


def collate_fn(batch):
    X, M, Y = zip(*batch)
    return torch.stack(X).float(), torch.stack(M).long(), torch.stack(Y).long()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Training
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, epoch, scaler):
    model.train()
    losses, correct, total = [], 0, 0
    use_amp = scaler is not None

    pbar = tqdm(loader, desc=f"Ep {epoch}")
    for xb, maskb, labels in pbar:
        xb, maskb, labels = xb.to(device), maskb.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            out        = model(xb, padding_mask=maskb, raw_x=xb, labels=labels)
            loss_cls   = criterion(out["cls_logits"], labels)
            loss_route = out.get("loss_route", torch.tensor(0.0, device=device))
            loss       = loss_cls + loss_route

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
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
    f1_macro = f1_score(y_true, y_pred, average="macro",  zero_division=0)
    f1_per   = f1_score(y_true, y_pred, average=None,     zero_division=0)
    cm       = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    return {"acc": acc, "f1_macro": f1_macro, "f1_per": f1_per, "cm": cm}


@torch.no_grad()
def evaluate_tta(model, loader, device, n_tta: int = 5, noise_std: float = 0.03):
    """
    Test-Time Augmentation: run n_tta noisy forward passes and average
    the softmax probabilities before taking argmax.

    Reduces prediction variance for ambiguous boundary sequences.
    Only Gaussian sensor noise is applied (channels 2+) to preserve
    time and mask structure.
    """
    model.eval()
    all_preds, all_labels = [], []

    for xb, maskb, labels in tqdm(loader, desc="TTA Eval", leave=False):
        xb, maskb = xb.to(device), maskb.to(device)
        B = xb.size(0)

        # Accumulate soft probabilities over n_tta passes
        probs_accum = torch.zeros(B, NUM_CLASSES, device=device)
        for t in range(n_tta):
            if t == 0:
                xb_aug = xb  # first pass: clean
            else:
                xb_aug = xb.clone()
                xb_aug[:, 2:, :] += torch.randn_like(xb_aug[:, 2:, :]) * noise_std

            out = model(xb_aug, padding_mask=maskb, raw_x=xb_aug)
            probs_accum += F.softmax(out["cls_logits"].float(), dim=-1)

        preds = (probs_accum / n_tta).argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    acc      = float((y_pred == y_true).mean())
    f1_macro = f1_score(y_true, y_pred, average="macro",  zero_division=0)
    f1_per   = f1_score(y_true, y_pred, average=None,     zero_division=0)
    cm       = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    return {"acc": acc, "f1_macro": f1_macro, "f1_per": f1_per, "cm": cm}


def print_metrics(metrics, prefix="Val"):
    print(f"[{prefix}] acc={metrics['acc']:.4f}  F1-macro={metrics['f1_macro']:.4f}")
    for i, f1 in enumerate(metrics["f1_per"]):
        print(f"       {INT_TO_LABEL[i]:28s}: F1={f1:.4f}")
    labels_str = [INT_TO_LABEL[i] for i in range(NUM_CLASSES)]
    print(f"  Confusion matrix (rows=true, cols=pred):")
    header = "  " + "".join(f"{l[:7]:>9}" for l in labels_str)
    print(header)
    for i, row in enumerate(metrics["cm"]):
        print(f"  {labels_str[i][:7]:<9}" + "".join(f"{v:>9}" for v in row))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    print(f"[Device] {device}")

    # ── Load & split ──────────────────────────────────────────────────────────
    print(f"[Data] Loading {args.train_csv} ...")
    df = pd.read_csv(args.train_csv)
    print(f"  rows={len(df)}, sequences={df['sequence_id'].nunique()}")

    all_vids         = sorted(df["sequence_id"].unique())
    tr_vids, va_vids = train_test_split(
        all_vids, test_size=0.2, random_state=args.seed
    )
    df_train = df[df["sequence_id"].isin(tr_vids)]
    df_val   = df[df["sequence_id"].isin(va_vids)]

    # ── Preprocessor ──────────────────────────────────────────────────────────
    preprocessor = APSPreprocessor(
        patch_len   = args.patch_len,
        stride      = args.patch_len,    # non-overlapping patches
        max_patches = args.max_patches,
    )
    preprocessor.fit(df_train)

    v_train = preprocessor.build_vehicle_sequences(df_train, mode="train")
    v_val   = preprocessor.build_vehicle_sequences(df_val,   mode="val")

    # ── Class-balanced sampler ────────────────────────────────────────────────
    train_labels  = np.array([v["label_int"] for v in v_train])
    class_counts  = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.float64)
    sample_weights = 1.0 / class_counts[train_labels]
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights).double(), len(sample_weights)
    )

    loader_tr  = DataLoader(
        APSClsDataset(v_train, preprocessor, augment=True),
        batch_size=args.batch_size, sampler=sampler,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )
    loader_val = DataLoader(
        APSClsDataset(v_val, preprocessor, augment=False),
        batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    from src.modules.bge_m3Encoder_aps import APSHybridBGEEncoder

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
        num_surv_bins   = 0,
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
        encoder_cls             = APSHybridBGEEncoder,
    )

    model     = ScaniaFaultModel(cfg).to(device)
    criterion = FocalLoss(gamma=args.focal_gamma, label_smoothing=args.label_smoothing,
                          num_classes=NUM_CLASSES)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_epochs, args.epochs)
    print(f"[Scheduler] Linear warmup {args.warmup_epochs} ep, then cosine to ep {args.epochs}.")

    # ── SWA setup ─────────────────────────────────────────────────────────────
    swa_start_epoch = max(1, int(args.epochs * args.swa_start_frac))
    swa_model       = AveragedModel(model)
    swa_scheduler   = optim.swa_utils.SWALR(
        optimizer, swa_lr=args.swa_lr,
        anneal_epochs=max(1, args.epochs - swa_start_epoch),
    )
    swa_enabled     = args.swa_start_frac < 1.0
    swa_started     = False
    print(
        f"[SWA] {'enabled' if swa_enabled else 'disabled'}, "
        f"start_epoch={swa_start_epoch}, swa_lr={args.swa_lr}"
    )

    # ── Train loop ────────────────────────────────────────────────────────────
    save_dir = os.path.dirname(os.path.abspath(args.save_path))
    os.makedirs(save_dir, exist_ok=True)

    # AMP GradScaler — halves memory, 2-4x faster on tensor-core GPUs
    use_amp = device.type == "cuda"
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None
    if use_amp:
        print("[AMP] Mixed-precision training enabled (fp16).")

    best_f1    = -1.0
    no_improve = 0

    print(f"\n[Train] Starting — {len(v_train)} train / {len(v_val)} val sequences")
    for epoch in range(1, args.epochs + 1):
        tr_logs = train_one_epoch(model, loader_tr, optimizer, criterion, device, epoch, scaler)

        # Switch to SWA once swa_start_epoch is reached
        if swa_enabled and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            if not swa_started:
                swa_started = True
                print(f"[SWA] started at epoch {epoch}")
        else:
            scheduler.step()

        print(f"[Ep {epoch:03d}] loss={tr_logs['loss']:.4f}  train_acc={tr_logs['acc']:.4f}")

        m = evaluate(model, loader_val, device)
        print_metrics(m, prefix=f"Ep{epoch:03d}-Val")

        if m["f1_macro"] > best_f1 + 1e-4:
            best_f1    = m["f1_macro"]
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"  --> New best F1-macro={best_f1:.4f}  saved -> {args.save_path}")
        else:
            no_improve += 1
            print(f"  --> Patience {no_improve}/{args.patience}")
            if no_improve >= args.patience and not swa_started:
                # Only early-stop before SWA starts; once SWA is running, always finish
                print("Early stopping.")
                break

    # ── SWA finalization ──────────────────────────────────────────────────────
    if swa_started:
        print("\n[SWA] Updating BN statistics ...")
        update_bn(loader_tr, swa_model, device=device)

        print("[SWA] Evaluating SWA model ...")
        m_swa = evaluate(swa_model, loader_val, device)
        print_metrics(m_swa, prefix="SWA-Val")

        m_swa_tta = evaluate_tta(swa_model, loader_val, device,
                                  n_tta=args.n_tta, noise_std=args.tta_noise)
        print_metrics(m_swa_tta, prefix=f"SWA-TTA(n={args.n_tta})-Val")

        if m_swa_tta["f1_macro"] > best_f1:
            best_f1 = m_swa_tta["f1_macro"]
            swa_path = args.save_path.replace(".pt", "_swa.pt")
            torch.save(swa_model.state_dict(), swa_path)
            print(f"  --> SWA+TTA best F1-macro={best_f1:.4f}  saved -> {swa_path}")
        elif m_swa["f1_macro"] > best_f1:
            best_f1 = m_swa["f1_macro"]
            swa_path = args.save_path.replace(".pt", "_swa.pt")
            torch.save(swa_model.state_dict(), swa_path)
            print(f"  --> SWA best F1-macro={best_f1:.4f}  saved -> {swa_path}")
    else:
        # TTA on the best checkpoint even without SWA
        print("\n[TTA] Evaluating best checkpoint with TTA ...")
        model.load_state_dict(torch.load(args.save_path, map_location=device))
        m_tta = evaluate_tta(model, loader_val, device,
                              n_tta=args.n_tta, noise_std=args.tta_noise)
        print_metrics(m_tta, prefix=f"TTA(n={args.n_tta})-Val")

    print(f"\n[Done] Best val F1-macro={best_f1:.4f},  ckpt={args.save_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train ScaniaFaultModel on APS dataset")

    p.add_argument("--train_csv",
                   default="./dataset/aps/scania_aps_timeseries_long.csv")
    p.add_argument("--save_path",  default="checkpoints/aps_cls_best.pt")

    p.add_argument("--epochs",          type=int,   default=80)
    p.add_argument("--batch_size",      type=int,   default=64)
    p.add_argument("--lr",              type=float, default=2e-4)
    p.add_argument("--weight_decay",    type=float, default=1e-2)
    p.add_argument("--num_workers",     type=int,   default=2)
    p.add_argument("--device",          default="cuda")
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--patience",        type=int,   default=18)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--warmup_epochs",   type=int,   default=5,
                   help="Linear LR warmup before cosine decay")
    p.add_argument("--focal_gamma",     type=float, default=2.0,
                   help="Focal loss gamma; 0.0 = standard cross-entropy")

    # Patch parameters — match generate_data.py default (seq_len=500, sample_rate=50Hz)
    # 500 steps / 10 stride = 50 non-overlapping patches of 10 steps (0.2s) each
    p.add_argument("--patch_len",    type=int, default=10)
    p.add_argument("--max_patches",  type=int, default=50)

    p.add_argument("--rformer_dim",   type=int, default=128)
    p.add_argument("--rformer_head",  type=int, default=4)
    p.add_argument("--rformer_layer", type=int, default=2)

    # num_experts=6 matches the 6 APS fault classes
    p.add_argument("--num_experts",   type=int,   default=6)
    p.add_argument("--moe_hidden",    type=int,   default=512)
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
    p.add_argument("--router_scale",   type=float, default=20.0)

    # ── SWA ──────────────────────────────────────────────────────────────────
    p.add_argument("--swa_start_frac", type=float, default=0.75,
                   help="Fraction of total epochs when SWA starts (0.75 = last 25%%)")
    p.add_argument("--swa_lr",         type=float, default=5e-5,
                   help="Constant SWA learning rate during averaging phase")

    # ── TTA ──────────────────────────────────────────────────────────────────
    p.add_argument("--n_tta",      type=int,   default=5,
                   help="Number of TTA forward passes (1 clean + n_tta-1 noisy)")
    p.add_argument("--tta_noise",  type=float, default=0.03,
                   help="Gaussian noise std applied to sensor channels during TTA")

    main(p.parse_args())
